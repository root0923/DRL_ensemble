import os
from datetime import datetime
import pandas as pd
from Environment import StockTradingEnv_test
from sampler_asyn import MemorySampler
from PPO_LSTM import PPO_LSTM
from PPO_GRU import PPO_GRU
from PPO_transformer import PPO_transformer
from tensorboardX import SummaryWriter
import torch.multiprocessing as mp
import numpy as np


class args(object):
    tic = ['600515.SH']
    window_size = 10

    log_dir = f'./log/{tic[0]}'

    num_workers = 5
    mini_batch_size = 40
    batch_size = 200
    update_batch_size = 128

    state_space = (30, 8)
    initial_amount = 1000000

    num_iterations = 500

    gamma = 0.99

    K_epochs = 5
    eps_clip = 0.2

    lr_rnn = 1e-3
    lr_actor = 1e-3  # learning rate for actor network
    lr_critic = 1e-3  # learning rate for critic network

    device = 'cpu'

    train_file = f"./dataset/full_pre_data/{tic[0]}.csv"

    train_data = pd.read_csv(train_file)
    train_data["date"] = pd.to_datetime(train_data["date"], format="%Y-%m-%d")
    df = train_data

    action_dim = 3


def train(writer, train_data, model_name, model_type, ppo_agent):
    args.df = train_data
    
    print("============================================================================================")
    print(f"开始训练模型: {model_type} - {model_name}")
    print(f"训练数据时间范围: {train_data['date'].min()} 到 {train_data['date'].max()}")

    sampler = MemorySampler(args)

    # track total training time
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)

    print("============================================================================================")

    ################### checkpointing ###################
    directory = args.log_dir + f'/{model_type}/{model_name}/models'
    if not os.path.exists(directory):
        os.makedirs(directory)
    #####################################################
    no_improvement_count = 0
    best_window_reward = float('-inf')
    reward_history = []

    for i_iteration in range(args.num_iterations):
        memory = sampler.sample(ppo_agent)
        batch = memory.sample()
        rewards = list(batch.reward)
        done = list(batch.done)

        ppo_agent.buffer.rewards.extend(rewards)
        ppo_agent.buffer.state_values.extend(list(batch.value))
        ppo_agent.buffer.is_terminals.extend(done)
        ppo_agent.buffer.actions.extend(list(batch.action))
        ppo_agent.buffer.states.extend(batch.state)
        ppo_agent.buffer.logprobs.extend(list(batch.logproba))
        ppo_agent.buffer.masks.extend(batch.mask)

        # update PPO agent
        print(
            "--------------------------------------------------------------------------------------------")
        current_reward = sum(batch.reward)
        print("iteration {}: total_rewards {}.".format(i_iteration+1, round(current_reward, 2)))
        # writer.add_scalar(f"{model_type}/{model_name}/train_reward", round(current_reward, 2), i_iteration+1)
        ppo_agent.update(args.update_batch_size, writer)

        # 记录奖励历史
        reward_history.append(current_reward)
        
        # 使用滑动窗口计算平均奖励
        if len(reward_history) >= args.window_size:
            current_window_reward = np.mean(reward_history[-args.window_size:])
            
            # 检查滑动窗口平均奖励是否有提升
            if current_window_reward > best_window_reward:
                best_window_reward = current_window_reward
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                
            if no_improvement_count >= args.window_size:
                print(f"滑动窗口平均奖励连续{args.window_size}次没有超过历史最高值，停止训练")
                ppo_agent.save(directory + f'/model_final.pth')
                break
            
        if i_iteration == args.num_iterations - 1:
            ppo_agent.save(directory + f'/model_final.pth')

    # print total training time
    sampler.close()
    print("============================================================================================")
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print("============================================================================================")


if __name__ == '__main__':
    mp.set_start_method('spawn')

    train_periods = [
        ("2017-01-01", "2022-12-31", "model_17_22"),
        # ("2017-04-01", "2023-03-31", "model_17_04_23_03"),
        # ("2017-07-01", "2023-06-30", "model_17_07_23_06"),
        # ("2017-10-01", "2023-09-30", "model_17_10_23_09"),
        # ("2018-01-01", "2023-12-31", "model_18_01_23_12"),
        # ("2018-04-01", "2024-03-31", "model_18_04_24_03"),
        # ("2018-07-01", "2024-06-30", "model_18_07_24_06"),
        # ("2018-10-01", "2024-09-30", "model_18_10_24_09"),
        # ("2019-01-01", "2024-12-31", "model_19_01_24_12"),
        # ("2019-04-01", "2025-03-31", "model_19_04_25_03"),
    ]
    
    # 读取完整数据
    full_data = args.df
    
    # writer = SummaryWriter(logdir=args.log_dir, comment="-stock trading")
    writer = None
    
    # 定义模型类型
    model_types = ["LSTM", "GRU", "transformer"]
    model_classes = [PPO_LSTM, PPO_GRU, PPO_transformer]
    
    for start_date, end_date, model_name in train_periods:
        # 筛选当前时间窗口的训练数据
        train_data = full_data[(full_data['date'] >= start_date) & (full_data['date'] <= end_date)]
        train_data.reset_index(inplace=True, drop=True)
        
        # 训练三种不同的模型
        for model_type, model_class in zip(model_types, model_classes):
            # 初始化一个新的PPO agent
            ppo_agent = model_class(args.state_space, args.action_dim, args.lr_rnn, args.lr_actor, args.lr_critic, args.gamma, args.K_epochs, args.eps_clip)
            
            # 训练模型
            train(writer, train_data, model_name, model_type, ppo_agent)
            
            print(f"模型 {model_type} - {model_name} 训练完成")
            print("--------------------------------------------------------------------------------------------")
