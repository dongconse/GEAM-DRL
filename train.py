import os
import time
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from my_env.deua_env import DynamicEUAEnv
from nets.attention_net import AttentionNet
from util.torch_utils import seed_torch, create_graph_from_server_list
from util.utils import get_logger
from data.eua_dataset import get_dataset, DATASET_VERSION


def build_run_signature(train_config, data_config, model_config, env_config):
    """Signature used to avoid auto-resuming a checkpoint from a different setup."""
    return {
        'x_end': float(data_config['x_end']),
        'y_end': float(data_config['y_end']),
        'miu': float(data_config['miu']),
        'sigma': float(data_config['sigma']),
        'max_cov': float(data_config['max_cov']),
        'total_sec': int(data_config['total_sec']),
        'user_num_per_sec': int(data_config['user_num_per_sec']),
        'user_stay_miu': float(data_config['user_stay_miu']),
        'user_stay_sigma': float(data_config['user_stay_sigma']),
        'data_size': {k: int(v) for k, v in data_config['data_size'].items()},
        'server_embedding_type': str(model_config['server_embedding_type']),
        'user_embedding_type': str(model_config.get('user_embedding_type', 'linear')),
        'decoder_type': str(model_config.get('decoder_type', 'pointer')),
        'gnn_layers': int(model_config.get('gnn_layers', 1)),
        'hidden_dim': int(model_config['hidden_dim']),
        'capacity_reward_rate': float(env_config['capacity_reward_rate']),
        'train_type': str(train_config['train_type']),
        'dataset_version': str(DATASET_VERSION),
    }


def train(config):
    train_config, data_config, model_config, env_config = (config['train'], config['data'],
                                                           config['model'], config['env'])
    device = train_config['device'] if torch.cuda.is_available() else 'cpu'
    print('Using device: {}'.format(device))
    # Seed BEFORE dataset generation: deleting a cached .npz and regenerating it must
    # produce the same data as the previous run.
    seed_torch()
    signature = build_run_signature(train_config, data_config, model_config, env_config)
    latest_path = os.path.join(train_config['dir_name'], 'latest.pt')
    dataset = get_dataset(data_config['x_end'], data_config['y_end'], data_config['miu'], data_config['sigma'],
                          data_config['total_sec'], data_config['user_num_per_sec'],
                          data_config['user_stay_miu'], data_config['user_stay_sigma'],
                          data_config['data_size'], data_config['max_cov'], device, train_config['dir_name'])
    train_loader = DataLoader(dataset=dataset['train'], batch_size=train_config['batch_size'], shuffle=False)
    valid_loader = DataLoader(dataset=dataset['valid'], batch_size=train_config['batch_size'], shuffle=False)
    test_loader = DataLoader(dataset=dataset['test'], batch_size=train_config['batch_size'], shuffle=False)

    # Each sample carries its own arrival schedule, so the decoder now supports batch_size > 1.
    # Memory grows with batch_size * total_sec, so for very large effective batches use
    # gradient accumulation (train.accum_steps) instead of only raising batch_size.

    model = AttentionNet(6, 6, hidden_dim=model_config['hidden_dim'], device=device,
                         exploration_c=model_config['exploration_c'],
                         server_embedding_type=model_config['server_embedding_type'],
                         total_sec=data_config['total_sec'],
                         user_encoder_type=model_config.get('user_embedding_type', 'linear'),
                         decoder_type=model_config.get('decoder_type', 'pointer'),
                         gnn_layers=int(model_config.get('gnn_layers', 1)))
    # Per-sample exit queues: each sample releases capacity according to its own session durations.
    env = DynamicEUAEnv(data_config['user_num_per_sec'], data_config['total_sec'], env_config['capacity_reward_rate'],
                        user_stay_batch_same=False)
    optimizer = Adam(model.parameters(), lr=train_config['lr'])
    train_type = train_config['train_type']

    # Resume: explicit need_continue wins, otherwise auto_resume picks <dir_name>/latest.pt.
    # latest.pt is overwritten at the end of every epoch and removed after a completed run.
    resume_path = None
    if model_config.get('need_continue'):
        resume_path = model_config['continue_model_filename']
    elif train_config.get('auto_resume', False) and os.path.exists(latest_path):
        resume_path = latest_path

    start_epoch = 0
    if resume_path:
        checkpoint = torch.load(resume_path, map_location='cpu')
        if not isinstance(checkpoint, dict) or 'model' not in checkpoint:
            raise ValueError("{} is not a resumable .pt checkpoint (use the .pt, not the .mdl)."
                             .format(resume_path))
        checkpoint_signature = checkpoint.get('signature')
        if checkpoint_signature is not None and checkpoint_signature != signature:
            if model_config.get('need_continue'):
                raise ValueError("Checkpoint signature does not match config.yaml; refusing to resume. "
                                 "Set model.need_continue: False to start fresh.")
            print("auto_resume: {} was produced by a different configuration; starting fresh."
                  .format(resume_path))
            checkpoint = None
        elif checkpoint_signature is None and not model_config.get('need_continue'):
            print("auto_resume: {} has no signature (old checkpoint); starting fresh."
                  .format(resume_path))
            checkpoint = None

        if checkpoint is not None:
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if model_config.get('continue_lr', 0) != 0:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = model_config['continue_lr']
            start_epoch = checkpoint['epoch'] + 1
            print("Resumed from {} at epoch {} (next epoch: {})"
                  .format(resume_path, checkpoint['epoch'], start_epoch))
    else:
        print("Starting a new training run (no checkpoint to resume).")

    # Older checkpoints may not contain initial_lr, which ExponentialLR needs when
    # last_epoch != -1.
    for param_group in optimizer.param_groups:
        param_group.setdefault('initial_lr', param_group['lr'])

    # Multiply by lr_decay each epoch.
    lr_scheduler = ExponentialLR(optimizer, train_config['lr_decay'], last_epoch=start_epoch - 1)
    print("Current learning rate:", lr_scheduler.get_last_lr())

    if start_epoch >= train_config['epochs']:
        raise ValueError("Checkpoint is already at epoch {} but train.epochs is {}; "
                         "increase train.epochs to continue."
                         .format(start_epoch - 1, train_config['epochs']))

    critic_exp_mvg_avg = torch.zeros(1, device=device)

    dir_name = ("" + time.strftime('%m%d%H%M', time.localtime(time.time()))
                + "_server_" + str(data_config['x_end']) + "_" + str(data_config['y_end'])
                + "_miu_" + str(data_config['miu']) + "_sigma_" + str(data_config['sigma'])
                + "_user_num_per_sec_" + str(data_config['user_num_per_sec'])
                + "_user_stay_miu_" + str(data_config['user_stay_miu'])
                + "_" + train_type + "_capa_rate_" + str(env_config['capacity_reward_rate'])
                + "_" + model_config['server_embedding_type']
                + "_user_" + str(model_config.get('user_embedding_type', 'linear'))
                + "_dec_" + str(model_config.get('decoder_type', 'pointer'))
                + "_gnnL" + str(int(model_config.get('gnn_layers', 1))))
    dir_name = os.path.join(train_config['dir_name'], dir_name)
    log_file_name = dir_name + '/log.log'

    os.makedirs(dir_name, exist_ok=True)
    tensorboard_writer = SummaryWriter(dir_name)
    logger = get_logger(log_file_name)
    now_exit = False

    start_time = time.time()
    all_valid_reward_list = []
    all_valid_user_list = []
    all_valid_server_list = []
    all_valid_capacity_list = []
    all_valid_experience_list = []
    best_r = float('inf')
    best_epoch_id = start_epoch
    best_index = 0
    best_time = 0
    total_batch_num = 0

    if model_config['server_embedding_type'] == 'gnn':
        graph = create_graph_from_server_list(dataset['train'].servers_tensor, device)
    else:
        graph = None

    # Increase batch_size when GPU memory allows; otherwise accumulate gradients via
    # accum_steps, so the effective batch is batch_size * accum_steps.
    accum_steps = max(1, int(train_config.get('accum_steps', 1)))
    accum_count = 0
    optimizer.zero_grad()

    # Temperature annealing: linearly decrease tau from temperature_start to
    # temperature_end (paper Section 4.5.3). If not configured, fall back to
    # exploration_c as the initial temperature for backward compatibility.
    temperature_start = float(model_config.get('temperature_start',
                                               model_config.get('exploration_c', 1.0)))
    temperature_end = float(model_config.get('temperature_end', 0.1))
    anneal_epochs = int(model_config.get('temperature_anneal_epochs', train_config['epochs']))

    for epoch in range(start_epoch, train_config['epochs']):
        # Temperature annealing (updated once per epoch; validation/test use the current tau)
        if anneal_epochs > 1:
            progress = min(max(epoch / (anneal_epochs - 1), 0.0), 1.0)
        else:
            progress = 0.0
        current_temperature = temperature_start + (temperature_end - temperature_start) * progress
        model.set_temperature(current_temperature)
        logger.info('Epoch {}: temperature tau = {:.4f}'.format(epoch, current_temperature))

        # Train
        model.train()
        model.policy = 'sample'
        model.beam_num = 1
        for batch_idx, (server_seq, user_seq, masks, nums) in enumerate(train_loader):
            server_seq, user_seq, masks = server_seq.to(device), user_seq.to(device), masks.to(device)
            # Each sample has its own arrival schedule [B, total_sec]; sampled and
            # greedy rollouts share the same one.
            nums = nums.cpu().numpy()

            reward, actions_probs, _, indicators = model(env, user_seq, server_seq, masks, graph, has_user_num_per_sec=nums)
            user_allocated_props, server_costs, capacity_used_props, user_experience = indicators[:4]

            tensorboard_writer.add_scalar('train/train_batch_reward', -torch.mean(reward), total_batch_num)
            total_batch_num += 1

            if train_type == 'REINFORCE':
                if batch_idx == 0:
                    critic_exp_mvg_avg = reward.mean()
                else:
                    critic_exp_mvg_avg = (critic_exp_mvg_avg * train_config['beta']) \
                                         + ((1. - train_config['beta']) * reward.mean())
                advantage = reward - critic_exp_mvg_avg.detach()

            elif train_type == 'SCST':
                model.policy = 'greedy'
                with torch.no_grad():
                    reward2, _, _, _ = model(env, user_seq, server_seq, masks, graph, has_user_num_per_sec=nums)
                    advantage = reward - reward2
                model.policy = 'sample'

            else:
                raise NotImplementedError

            # Subtract the batch mean of the advantage: this removes the common offset
            # of the batch (whether it is overall better or worse than greedy). It is an
            # action-independent baseline that reduces gradient variance (skipped when
            # batch=1).
            if advantage.numel() > 1:
                advantage = advantage - advantage.mean()

            log_probs = torch.zeros(user_seq.size(0), device=device)
            for prob in actions_probs:
                # Clamp each action probability, NOT the summed log-prob. An episode has
                # ~total_sec*users actions, so the sum is easily below -1000; clipping the
                # sum would replace it with a constant and produce exactly zero gradients.
                log_probs += torch.log(prob.clamp_min(1e-12))

            # torch.dot already sums over the batch; divide by batch size so the gradient
            # scale does not grow with batch_size.
            reinforce = torch.dot(advantage.detach(), log_probs) / user_seq.size(0)
            actor_loss = reinforce

            (actor_loss / accum_steps).backward()
            accum_count += 1
            if accum_count == accum_steps or (batch_idx + 1) == len(train_loader):
                # The policy-gradient loss sums one log-prob per user, so its norm grows with the
                # episode length; clip it to avoid single-batch spikes destabilising training.
                if train_config.get('max_grad_norm'):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_config['max_grad_norm'])
                optimizer.step()
                optimizer.zero_grad()
                accum_count = 0

            logger.info(
                'Epoch {}: Train [{}/{} ({:.1f}%)]\tR: {:.6f}\tuser_props: {:.6f}'
                '\tserver_costs: {:.6f}\tcapacity_props: {:.6f}\tuser_experience: {:.6f}'.format(
                    epoch,
                    min((batch_idx + 1) * train_config['batch_size'], data_config['data_size']['train']),
                    data_config['data_size']['train'],
                    100. * (batch_idx + 1) / len(train_loader),
                    -torch.mean(reward),
                    torch.mean(user_allocated_props),
                    torch.mean(server_costs),
                    torch.mean(capacity_used_props),
                    torch.mean(user_experience)
                ))

        tensorboard_writer.add_scalar('train/train_reward', -torch.mean(reward), epoch)
        tensorboard_writer.add_scalar('train/train_user_allocated_props', torch.mean(user_allocated_props), epoch)
        tensorboard_writer.add_scalar('train/train_server_costs', torch.mean(server_costs), epoch)
        tensorboard_writer.add_scalar('train/train_capacity_used_props', torch.mean(capacity_used_props), epoch)
        tensorboard_writer.add_scalar('train/train_user_experience', torch.mean(user_experience), epoch)

        # Crash-safe checkpoint: overwritten at the end of every epoch and consumed by
        # auto_resume. A Ctrl+C after this point loses at most the current epoch.
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'epoch': epoch, 'temperature': current_temperature,
                    'signature': signature}, latest_path)

        # Valid and Test
        model.eval()
        model.policy = 'greedy'
        logger.info('')
        with (torch.no_grad()):
            # Validation
            valid_R_list = []
            valid_user_allocated_props_list = []
            valid_server_costs_list = []
            valid_capacity_used_props_list = []
            valid_user_experience_list = []
            model.policy = 'greedy'
            model.beam_num = 1
            for batch_idx, (server_seq, user_seq, masks, nums) in enumerate(valid_loader):
                server_seq, user_seq, masks = server_seq.to(device), user_seq.to(device), masks.to(device)
                nums = nums.cpu().numpy()

                reward, _, _, indicators = model(env, user_seq, server_seq, masks, graph, has_user_num_per_sec=nums)
                user_allocated_props, server_costs, capacity_used_props, user_experience = indicators[:4]

                logger.info(
                    'Epoch {}: Valid [{}/{} ({:.1f}%)]\tR: {:.6f}\tuser_props: {:.6f}'
                    '\tserver_costs: {:.6f}\tcapacity_props: {:.6f}\tuser_experience: {:.6f}'.format(
                        epoch,
                        min((batch_idx + 1) * train_config['batch_size'], data_config['data_size']['valid']),
                        data_config['data_size']['valid'],
                        100. * (batch_idx + 1) / len(valid_loader),
                        -torch.mean(reward),
                        torch.mean(user_allocated_props),
                        torch.mean(server_costs),
                        torch.mean(capacity_used_props),
                        torch.mean(user_experience)
                    ))

                valid_R_list.append(reward)
                valid_user_allocated_props_list.append(user_allocated_props)
                valid_server_costs_list.append(server_costs)
                valid_capacity_used_props_list.append(capacity_used_props)
                valid_user_experience_list.append(user_experience)

            valid_R_list = torch.cat(valid_R_list)
            valid_user_allocated_props_list = torch.cat(valid_user_allocated_props_list)
            valid_server_costs_list = torch.cat(valid_server_costs_list)
            valid_capacity_used_props_list = torch.cat(valid_capacity_used_props_list)
            valid_user_experience_list = torch.cat(valid_user_experience_list)
            valid_r = torch.mean(valid_R_list)
            valid_user_alloc = torch.mean(valid_user_allocated_props_list)
            valid_server_cos = torch.mean(valid_server_costs_list)
            valid_capacity_use = torch.mean(valid_capacity_used_props_list)
            valid_user_exper = torch.mean(valid_user_experience_list)
            logger.info('Epoch {}: Valid \tR: {:.6f}\tuser_props: {:.6f}\tserver_costs: {:.6f}'
                        '\tcapacity_props: {:.6f}\tuser_experience: {:.6f}'
                        .format(epoch, -valid_r, valid_user_alloc, valid_server_cos, valid_capacity_use,
                                valid_user_exper))

            tensorboard_writer.add_scalar('valid/valid_reward', -valid_r, epoch)
            tensorboard_writer.add_scalar('valid/valid_user_allocated_props', valid_user_alloc, epoch)
            tensorboard_writer.add_scalar('valid/valid_server_costs', valid_server_cos, epoch)
            tensorboard_writer.add_scalar('valid/valid_capacity_used_props', valid_capacity_use, epoch)
            tensorboard_writer.add_scalar('valid/valid_user_experience', valid_user_exper, epoch)

            all_valid_reward_list.append(valid_r)
            all_valid_user_list.append(valid_user_alloc)
            all_valid_server_list.append(valid_server_cos)
            all_valid_capacity_list.append(valid_capacity_use)
            all_valid_experience_list.append(valid_user_exper)

            # Update best model BEFORE saving so the filename stats and the weights
            # belong to the same epoch.
            if valid_r < best_r:
                best_r = valid_r
                best_epoch_id = epoch
                best_index = len(all_valid_reward_list) - 1
                best_time = 0
                logger.info("best reward in this training session\n")
            else:
                best_time += 1
                logger.info("The performance has not improved for {} epochs.\n".format(best_time))

            # Save the best-so-far model. best_index indexes the lists of THIS run, so
            # resuming from a checkpoint can never produce a negative index.
            model_filename = dir_name + "/" + time.strftime(
                '%m%d%H%M', time.localtime(time.time())
            ) + "_{:.2f}_{:.2f}_{:.2f}_{:.2f}_Epoch_{}".format(
                all_valid_user_list[best_index] * 100,
                all_valid_server_list[best_index] * 100,
                all_valid_capacity_list[best_index] * 100,
                all_valid_experience_list[best_index],
                epoch) + '.mdl'
            torch.save(model.state_dict(), model_filename)
            logger.info("Model saved in: {}".format(model_filename))

            # Test
            test_R_list = []
            test_user_allocated_props_list = []
            test_server_costs_list = []
            test_capacity_used_props_list = []
            test_user_experience_list = []
            for batch_idx, (server_seq, user_seq, masks, nums) in enumerate(test_loader):
                server_seq, user_seq, masks = server_seq.to(device), user_seq.to(device), masks.to(device)
                nums = nums.cpu().numpy()

                reward, _, _, indicators = model(env, user_seq, server_seq, masks, graph, has_user_num_per_sec=nums)
                user_allocated_props, server_costs, capacity_used_props, user_experience = indicators[:4]

                logger.info(
                    'Epoch {}: Test [{}/{} ({:.1f}%)]\tR: {:.6f}\tuser_props: {:.6f}'
                    '\tserver_costs: {:.6f}\tcapacity_props: {:.6f}\tuser_experience: {:.6f}'.format(
                        epoch,
                        min((batch_idx + 1) * train_config['batch_size'], data_config['data_size']['test']),
                        data_config['data_size']['test'],
                        100. * (batch_idx + 1) / len(test_loader),
                        -torch.mean(reward),
                        torch.mean(user_allocated_props),
                        torch.mean(server_costs),
                        torch.mean(capacity_used_props),
                        torch.mean(user_experience)
                    ))

                test_R_list.append(reward)
                test_user_allocated_props_list.append(user_allocated_props)
                test_server_costs_list.append(server_costs)
                test_capacity_used_props_list.append(capacity_used_props)
                test_user_experience_list.append(user_experience)

            test_R_list = torch.cat(test_R_list)
            test_user_allocated_props_list = torch.cat(test_user_allocated_props_list)
            test_server_costs_list = torch.cat(test_server_costs_list)
            test_capacity_used_props_list = torch.cat(test_capacity_used_props_list)
            test_user_experience_list = torch.cat(test_user_experience_list)

            test_r = torch.mean(test_R_list)
            test_user_alloc = torch.mean(test_user_allocated_props_list)
            test_server_cos = torch.mean(test_server_costs_list)
            test_capacity_use = torch.mean(test_capacity_used_props_list)
            test_user_exper = torch.mean(test_user_experience_list)

            logger.info('Epoch {}: Test \tR: {:.6f}\tuser_props: {:.6f}\tserver_costs: {:.6f}'
                        '\tcapacity_props: {:.6f}\tuser_experience: {:.6f}'
                        .format(epoch, -test_r, test_user_alloc, test_server_cos, test_capacity_use, test_user_exper))
            tensorboard_writer.add_scalar('test/test_reward', -test_r, epoch)
            tensorboard_writer.add_scalar('test/test_user_allocated_props', test_user_alloc, epoch)
            tensorboard_writer.add_scalar('test/test_server_costs', test_server_cos, epoch)
            tensorboard_writer.add_scalar('test/test_capacity_used_props', test_capacity_use, epoch)
            tensorboard_writer.add_scalar('test/test_user_experience', test_user_exper, epoch)

        logger.info('')

        # If the validation reward does not improve for the specified number of epochs, stop training.
        if best_time >= train_config['wait_best_reward_epoch']:
            # Save a checkpoint of the model for continued training before exiting
            now_exit = True

        # Learning rate decay.
        lr_scheduler.step()
        logger.info("The learning rate is adjusted to:{}".format(optimizer.state_dict()['param_groups'][0]['lr']))

        # Save a checkpoint for continued training every interval epochs or before exiting.
        if epoch % train_config['save_model_epoch_interval'] == train_config['save_model_epoch_interval'] - 1 \
                or now_exit:
            model_filename = dir_name + "/" + time.strftime(
                '%m%d%H%M', time.localtime(time.time())
            ) + "_{:.2f}_{:.2f}_{:.2f}_{:.2f}".format(valid_user_alloc * 100,
                                                      valid_server_cos * 100,
                                                      valid_capacity_use * 100,
                                                      valid_user_exper) + '.pt'

            state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch,
                     'temperature': current_temperature, 'signature': signature}
            torch.save(state, model_filename)
            logger.info("The model has been saved to: {}".format(model_filename))

            if now_exit:
                break

    # A completed run must not be auto-resumed next time; explicit need_continue still works.
    if os.path.exists(latest_path):
        os.remove(latest_path)

    logger.info("The effect is as follows:")
    for i in range(len(all_valid_reward_list)):
        logger.info("Epoch: {}\treward: {:.6f}\tuser_props: {:.6f}"
                    "\tserver_costs: {:.6f}\tcapacity_props: {:.6f}\tuser_experience: {:.6f}"
                    .format(i + start_epoch, -all_valid_reward_list[i], all_valid_user_list[i],
                            all_valid_server_list[i], all_valid_capacity_list[i], all_valid_experience_list[i]))
    logger.info("Training ended, the {}th epoch had the best effect, the best reward: {:.6f}, user allocation rate: {:.6f},"
                "server cost: {:.6f}, resource utilization: {:.6f}, user experience: {:.6f}"
                .format(best_epoch_id, -best_r,
                        all_valid_user_list[best_index],
                        all_valid_server_list[best_index],
                        all_valid_capacity_list[best_index],
                        all_valid_experience_list[best_index]))
    end_time = time.time()
    logger.info("Training Time: {:.2f}h".format(((end_time - start_time) / 3600)))
    logger.info("The model has been saved to: {}".format(model_filename))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train GEAM-DRL or an ablation variant.')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='path to a config yaml (default: config.yaml)')
    cli_args = parser.parse_args()
    with open(cli_args.config, 'r', encoding='utf-8') as f:
        loaded_config = yaml.safe_load(f)
    print('Using config:', cli_args.config)
    train(loaded_config)
