import pandas as pd
from Environment import StockTradingEnv_test
from PPO_LSTM import PPO_LSTM
from PPO_GRU import PPO_GRU
from PPO_transformer import PPO_transformer
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
import os
import torch
import random

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 选择三个指数
# indices = ['600000.SH', '600941.SH', '600938.SH']
# index_titles = ['(a) 600000.SH', '(b) 600941.SH', '(c) 600938.SH']

# indices = ['601111.SH', '600845.SH', '600588.SH']
# index_titles = ['(a) 601111.SH', '(b) 600845.SH', '(c) 600588.SH']

indices = ['600803.SH', '600760.SH', '600585.SH']
index_titles = ['(a) 600803.SH', '(b) 600760.SH', '(c) 600585.SH']

# 准备子图
fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(14, 16))
plt.subplots_adjust(hspace=0.5, wspace=0.3)
update_freq = 90
window = 10

initial_amount = 1000000
short_window = 20
long_window = 55

state_space = (30, 8)
action_dim = 3

lr_rnn = 1e-3
lr_actor = 1e-3
lr_critic = 1e-3
gamma = 0.99
K_epochs = 5
eps_clip = 0.2
device = 'cpu'

# Buy and Hold策略实现
def buy_and_hold_strategy(data, initial_capital=1000000):
    """
    Buy and Hold策略实现
    :param data: 包含日期和价格数据的DataFrame
    :param initial_capital: 初始资金
    :return: 资金曲线
    """
    data = data.copy()
    
    # 在第一个交易日买入
    first_price = data.iloc[0]['close']
    shares = initial_capital // first_price
    cash = initial_capital - shares * first_price
    
    # 计算每日资产价值
    capital_curve = []
    for i in range(len(data)):
        current_price = data.iloc[i]['close']
        current_value = cash + shares * current_price
        capital_curve.append(current_value)
    
    return capital_curve

# Turtle策略实现
def turtle_trading_strategy(data, initial_capital=1000000, short_window=20, long_window=55):
    """
    Turtle交易策略实现
    :param data: 包含日期和价格数据的DataFrame
    :param initial_capital: 初始资金
    :param short_window: 短期窗口
    :param long_window: 长期窗口
    :return: 资金曲线
    """
    data = data.copy()
    
    # 计算短期和长期的移动平均线
    data['short_ma'] = data['close'].rolling(short_window).mean()
    data['long_ma'] = data['close'].rolling(long_window).mean()

    # 初始化变量
    capital = initial_capital
    position = 0  # 持仓数量
    capital_curve = []

    # 从第long_window-1行开始（索引从0开始），此时均线刚好计算完成
    for i in range(long_window-1, len(data)):
        current_price = data.iloc[i]['close']

        # 如果没有持仓
        if position == 0:
            # 如果短期均线大于长期均线，买入
            if data.iloc[i]['short_ma'] > data.iloc[i]['long_ma']:
                # 计算可买入的股票数量
                position = capital // current_price
                capital -= position * current_price
        else:
            # 如果短期均线小于长期均线，卖出
            if data.iloc[i]['short_ma'] < data.iloc[i]['long_ma']:
                capital += position * current_price
                position = 0

        # 计算当前资产总值
        current_value = capital + position * current_price
        capital_curve.append(current_value)

    # 返回资金曲线，长度为 len(data) - (long_window - 1)
    return capital_curve

# 随机策略实现
def random_trading_strategy(data, initial_capital=1000000):
    """
    随机交易策略实现
    :param data: 包含日期和价格数据的DataFrame
    :param initial_capital: 初始资金
    :return: 资金曲线
    """
    data = data.copy()
    
    # 初始化变量
    capital = initial_capital
    position = 0  # 持仓数量
    capital_curve = [capital]
    
    for i in range(1, len(data)):
        current_price = data.iloc[i]['close']
        
        # 随机生成动作：0-持有，1-买入，2-卖出
        action = random.randint(0, 2)
        
        # 如果没有持仓且动作为买入
        if position == 0 and action == 1:
            # 计算可买入的股票数量
            position = capital // current_price
            capital -= position * current_price
        # 如果有持仓且动作为卖出
        elif position > 0 and action == 2:
            capital += position * current_price
            position = 0
        
        # 计算当前资产总值
        current_value = capital + position * current_price
        capital_curve.append(current_value)
    
    return capital_curve

# 计算策略评估指标
def calculate_metrics(asset_values, dates):
    """
    计算策略的各项评估指标
    :param asset_values: 资产价值列表或Series
    :param dates: 对应的日期列表、Series或numpy数组
    :return: 收益率、年化收益率、最大回撤、夏普比率
    """
    # 转换dates为列表
    if isinstance(dates, pd.Series):
        dates = dates.to_list()
    elif isinstance(dates, np.ndarray):
        dates = dates.tolist()
    elif not isinstance(dates, list):
        dates = list(dates)

    # 转换为numpy数组以便计算
    if isinstance(asset_values, pd.Series):
        asset_values = asset_values.values
    
    # 计算总收益率
    total_return = (asset_values[-1] - asset_values[0]) / asset_values[0] * 100
    
    # 计算年化收益率
    if isinstance(dates[0], pd.Timestamp):
        start_date = dates[0]
        end_date = dates[-1]
    else:
        start_date = pd.to_datetime(dates[0])
        end_date = pd.to_datetime(dates[-1])
    
    years = (end_date - start_date).days / 365.25
    annual_return = ((1 + total_return/100) ** (1/years) - 1) * 100
    
    # 计算最大回撤
    max_drawdown = 0
    peak = asset_values[0]
    
    for value in asset_values:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak * 100
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    
    # 计算每日收益率
    daily_returns = []
    for i in range(1, len(asset_values)):
        daily_return = (asset_values[i] - asset_values[i-1]) / asset_values[i-1]
        daily_returns.append(daily_return)
    
    # 计算夏普比率 (假设无风险利率为0)
    if len(daily_returns) > 0:
        mean_return = np.mean(daily_returns)
        std_return = np.std(daily_returns)
        if std_return != 0:
            sharpe_ratio = mean_return / std_return * np.sqrt(252)  # 假设一年有252个交易日
        else:
            sharpe_ratio = 0
    else:
        sharpe_ratio = 0
    
    return total_return, annual_return, max_drawdown, sharpe_ratio

# 动态权重计算函数
def calculate_dynamic_weights(model_results, model_dates, current_date, lookback_months=3):
    """
    根据最近几个月的收益率表现计算动态权重
    :param model_results: 各模型的资金曲线字典
    :param model_dates: 各模型的日期字典
    :param current_date: 当前日期
    :param lookback_months: 回看月数
    :return: 权重列表
    """
    weights = []
    returns = []
    
    # 计算回看期的开始日期
    from datetime import timedelta
    lookback_date = current_date - timedelta(days=lookback_months * 30)
    
    for model_name in model_names:
        if model_name in model_results and model_name in model_dates:
            dates = model_dates[model_name]
            values = model_results[model_name]
            
            # 找到回看期内的数据
            lookback_indices = [i for i, date in enumerate(dates) if date >= lookback_date and date <= current_date]
            
            if len(lookback_indices) >= 2:
                # 计算期间收益率
                start_value = values[lookback_indices[0]]
                end_value = values[lookback_indices[-1]]
                period_return = (end_value - start_value) / start_value
                returns.append(max(period_return, 0))  # 负收益率设为0，避免负权重
            else:
                returns.append(0)
        else:
            returns.append(0)
    
    # 如果所有收益率都为0，使用等权重
    if sum(returns) == 0:
        weights = [1.0] * len(returns)
    else:
        # 根据收益率计算权重，收益率越高权重越大
        total_return = sum(returns)
        weights = [r / total_return for r in returns]
    
    return weights, returns

for row_idx, tic in enumerate(indices):

    # 预处理数据
    full_test_data = pd.read_csv(f"./dataset/full_pre_data/{tic}.csv")
    full_test_data["date"] = pd.to_datetime(full_test_data["date"], format="%Y-%m-%d")

    # 原始数据
    full_data = pd.read_csv(f"./dataset/full_data/{tic}.csv")
    full_data["date"] = pd.to_datetime(full_data["date"], format="%Y-%m-%d")

    models = [PPO_LSTM, PPO_GRU, PPO_transformer]
    model_names = ["LSTM", "GRU", "transformer"]

    # 模型名映射
    model_label_map = {
        "LSTM": "Agent-LSTM",
        "GRU": "Agent-GRU",
        "transformer": "Agent-TE"
    }

    # 记录初始资金用于buy and hold策略和turtle策略
    start_date = "2023-01-01"
    end_date = "2025-06-30"
    test_start_date = start_date
    test_end_date = end_date

    buy_and_hold_data = full_data[(full_data['date'] >= start_date) & (full_data['date'] <= end_date)].copy()

    # 计算Buy and Hold策略资金曲线
    buy_and_hold_asset = buy_and_hold_strategy(buy_and_hold_data, initial_amount)

    # 为Turtle策略准备数据，包含测试期之前的long_window天作为预热期
    # 找到测试开始日期的索引
    test_start_idx = full_data[full_data['date'] >= start_date].index[0]
    test_end_idx = full_data[full_data['date'] <= end_date].index[-1]

    # 获取包含预热期的数据（从test_start_idx-long_window开始到test_end_idx）
    # 确保有足够的历史数据来计算long_window天的均线
    warmup_start_idx = max(0, test_start_idx - long_window)
    turtle_data_with_warmup = full_data.iloc[warmup_start_idx:test_end_idx + 1].copy()
    turtle_data_with_warmup.reset_index(drop=True, inplace=True)

    # 计算Turtle策略资金曲线
    # turtle_asset_full从turtle_data_with_warmup的第long_window-1行开始，对应每一行
    turtle_asset_full = turtle_trading_strategy(turtle_data_with_warmup, initial_amount, short_window, long_window)

    # 提取测试期的资金曲线
    # turtle_data_with_warmup的第0行对应full_data的warmup_start_idx行
    # turtle_data_with_warmup的第(test_start_idx - warmup_start_idx)行对应test_start_date
    # turtle_asset_full的第0个元素对应turtle_data_with_warmup的第long_window-1行
    # 所以turtle_asset_full的第(test_start_idx - warmup_start_idx - (long_window-1))个元素对应test_start_date
    offset_in_warmup_data = test_start_idx - warmup_start_idx
    offset_in_asset = offset_in_warmup_data - (long_window - 1)
    turtle_asset = turtle_asset_full[offset_in_asset:]

    # 日期应该与buy_and_hold_data对齐
    turtle_dates = buy_and_hold_data['date'].values

    # 调试输出：检查长度对齐
    print(f"\n数据长度检查:")
    print(f"buy_and_hold_data长度: {len(buy_and_hold_data)}")
    print(f"buy_and_hold_asset长度: {len(buy_and_hold_asset)}")
    print(f"turtle_dates长度: {len(turtle_dates)}")
    print(f"turtle_asset长度: {len(turtle_asset)}")
    print(f"turtle_data_with_warmup长度: {len(turtle_data_with_warmup)}")
    print(f"turtle_asset_full长度: {len(turtle_asset_full)}")
    print(f"warmup_start_idx: {warmup_start_idx}, test_start_idx: {test_start_idx}")
    print(f"offset_in_warmup_data: {offset_in_warmup_data}, offset_in_asset: {offset_in_asset}")
    print(f"第一个测试日期: {buy_and_hold_data['date'].iloc[0]}")
    print(f"最后一个测试日期: {buy_and_hold_data['date'].iloc[-1]}")


    # 存储每个模型的资金曲线和日期
    model_results = {}
    model_dates = {}
    model_actions = {}  # 存储每个模型在每个时间点的动作

    # 对每个模型进行测试
    for i, model in enumerate(models):
        model_name = model_names[i]
        print(f"\n测试模型: {model_name} 在时间段: {test_start_date} 到 {test_end_date}")
        
        # 加载模型
        checkpoint_path = f"./log/{tic}/{model_name}/model_17_22/models/model_final.pth"
        if not os.path.exists(checkpoint_path):
            print(f"模型文件不存在: {checkpoint_path}，跳过此测试")
            continue
        
        print("加载模型: " + checkpoint_path)
        
        # 准备测试数据
        test_start_idx = full_test_data[full_test_data['date'] >= test_start_date].index[0]
        test_data = full_test_data.iloc[test_start_idx-30:full_test_data[full_test_data['date'] <= test_end_date].index[-1] + 1].copy()
        test_data.reset_index(inplace=True, drop=True)
        
        print(f"测试数据范围: {test_data['date'].min()} 到 {test_data['date'].max()}, 共 {len(test_data)} 个交易日")
        print(f"实际测试范围: {test_start_date} 到 {test_end_date}")
        
        # 初始化环境和代理
        env = StockTradingEnv_test(df=test_data, state_space=state_space, initial_amount=initial_amount)
        ppo_agent = model(state_space, action_dim, lr_rnn, lr_actor, lr_critic, gamma, K_epochs, eps_clip)
        ppo_agent.load(checkpoint_path)
        
        # 设置为评估模式，关闭Dropout
        ppo_agent.policy_old.eval()
        ppo_agent.policy.eval()
        
        print("--------------------------------------------------------------------------------------------")
        
        # 测试变量
        balance_list = [initial_amount]  # 初始资金
        period_dates = [test_data.iloc[29]['date']]  # 初始日期
        actions_list = []  # 记录模型的动作
        day = 29
        
        # 运行测试
        while day <= len(test_data) - 2:
            state = env.reset()
            done = False
            
            while not done:
                mask = env.action_mask()
                action = ppo_agent.select_action(state, mask, device, False)
                actions_list.append(action.item() if isinstance(action, torch.Tensor) else action)
                state, trades, done, balance, day = env.step(action)
                
                if day < len(test_data):
                    balance_list.append(balance+initial_amount)
                    period_dates.append(test_data.iloc[day]['date'])
        
        # 存储结果
        model_results[model_name] = balance_list
        model_dates[model_name] = period_dates
        model_actions[model_name] = actions_list
        
        print(f"模型 {model_name} 测试完成，最终资产: {balance_list[-1]}")
        print("============================================================================================")

    # 测试不同权重更新频率的集成模型
    print("\n测试不同权重更新频率的集成模型")



    # 加载所有模型
    ppo_agents = []
    for i, model in enumerate(models):
        model_name = model_names[i]
        checkpoint_path = f"./log/{tic}/{model_name}/model_17_22/models/model_final.pth"
        if os.path.exists(checkpoint_path):
            ppo_agent = model(state_space, action_dim, lr_rnn, lr_actor, lr_critic, gamma, K_epochs, eps_clip)
            ppo_agent.load(checkpoint_path)
            ppo_agent.policy_old.eval()
            ppo_agent.policy.eval()
            ppo_agents.append(ppo_agent)

    # 准备测试数据
    test_start_idx = full_test_data[full_test_data['date'] >= test_start_date].index[0]
    test_data = full_test_data.iloc[test_start_idx-30:full_test_data[full_test_data['date'] <= test_end_date].index[-1] + 1].copy()
    test_data.reset_index(inplace=True, drop=True)

    # 测试动态权重集成模型
    print(f"\n测试动态权重集成模型 (权重更新频率: {update_freq}天)")

    # 重新初始化环境
    env = StockTradingEnv_test(df=test_data, state_space=state_space, initial_amount=initial_amount)

    # 测试变量
    balance_list = [initial_amount]
    dates_list = [test_data.iloc[29]['date']]
    actions_list = []
    weights_history = []
    day = 29
    model_weights = [1.0/len(model_names)] * len(model_names)  # 初始等权重

    # 运行测试
    while day <= len(test_data) - 2:
        state = env.reset()
        done = False
        
        while not done:
            mask = env.action_mask()
            
            # 获取当前日期
            current_date = test_data.iloc[day+1]['date'] if day < len(test_data) else test_data.iloc[-1]['date']
            
            # 计算动态权重（按指定频率更新）
            if tic == '600938.SH':
                update_freq = 80
            if (day-29) % update_freq == 0 or (day-29) == 0:
                model_weights, recent_returns = calculate_dynamic_weights(model_results, model_dates, current_date)
                weights_history.append({
                    'date': current_date,
                    'weights': model_weights.copy(),
                    'returns': recent_returns.copy()
                })
            
            # 收集所有模型的动作概率分布
            all_probs = []
            for agent in ppo_agents:
                action_probs = agent.get_action_probs(state, mask, device)
                all_probs.append(action_probs)
            
            # 计算动态加权平均概率
            if len(all_probs) > 0:
                weighted_probs = torch.zeros_like(all_probs[0])
                total_weight = sum(model_weights[:len(all_probs)])
                
                if total_weight > 0:
                    for i, probs in enumerate(all_probs):
                        if i < len(model_weights):
                            weighted_probs += probs * model_weights[i]
                
                    weighted_probs = weighted_probs / total_weight
                else:
                    # 如果总权重为0，使用等权重
                    for probs in all_probs:
                        weighted_probs += probs
                    weighted_probs = weighted_probs / len(all_probs)
                
                # 根据加权概率选择动作
                final_action = torch.argmax(weighted_probs).item()
            else:
                final_action = 0
                
            actions_list.append(final_action)
            
            state, trades, done, balance, day = env.step(final_action)
            
            if day < len(test_data):
                balance_list.append(balance+initial_amount)
                dates_list.append(test_data.iloc[day]['date'])

    # 存储结果
    ensemble_results = {
        'balance': balance_list,
        'dates': dates_list,
        'actions': actions_list,
        'weights_history': weights_history
    }

    print(f"动态权重集成模型 (权重更新频率{update_freq}天) 测试完成，最终资产: {balance_list[-1]:.2f}")

    # 统计每个模型权重最大的次数
    max_weight_counts = {model_name: 0 for model_name in model_names}
    cnt = 0
    # 遍历权重历史记录
    for weight_record in weights_history:
        cnt+=1
        print(weight_record['date'])
        if cnt==1:
            continue
        
        weights = weight_record['weights']
        # 找出当前权重中最大值的索引
        max_weight_idx = weights.index(max(weights))
        # 对应模型名称的计数加1
        max_weight_counts[model_names[max_weight_idx]] += 1

    # 打印每个模型权重最大的次数
    print("\n每个模型权重最大的次数统计:")
    for model_name, count in max_weight_counts.items():
        print(f"模型 {model_name}: {count} 次")




    ax = axes[row_idx]
    colors = ['#FF6B6B', 'green','#4ECDC4', '#45B7D1', '#96CEB4', '#F18F01']
    # colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown']
    # linestyles = ['-', '--', '-.', ':', '-', '--']

    ax.plot(
    turtle_dates,
    turtle_asset,
    label='Turtle',
    color=colors[0],
    linestyle='-',
    linewidth=2
)

    # 绘制各个模型的资金曲线
    for i, model_name in enumerate(model_names):
        if model_name in model_results:
            ax.plot(model_dates[model_name], model_results[model_name], label=model_label_map[model_name], color=colors[i+2])

    # 绘制动态权重集成模型的资金曲线
    ax.plot(ensemble_results['dates'], ensemble_results['balance'], label='Ensemble(Ours)', color=colors[5], linestyle='--', linewidth=2)

    # ax_right.set_xlabel('日期', fontsize=16)
    ax.set_ylabel('资产价值', fontsize=16)
    ax.grid(True)
    ax.tick_params(axis='x', rotation=30, labelsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.legend(fontsize=14)
    # 计算并打印不同策略的评估指标
    print(f"\n====== 不同策略结果对比 ({start_date} 到 {end_date}) ======")
    print(f"初始资金: {initial_amount}")

    # 创建结果表格
    strategy_results_table = pd.DataFrame(columns=['Strategy', 'TR(%)', 'MDD(%)', 'SR'])

    # 计算Turtle策略的指标
    turtle_return, turtle_annual, turtle_drawdown, turtle_sharpe = calculate_metrics(turtle_asset, turtle_dates)
    strategy_results_table = pd.concat([strategy_results_table, pd.DataFrame({
        'Strategy': ['Turtle'],
        'TR(%)': [f"{turtle_return:.2f}"],
        'MDD(%)': [f"{turtle_drawdown:.2f}"],
        'SR': [f"{turtle_sharpe:.2f}"]
    })], ignore_index=True)

    # 计算各个模型的指标
    for model_name in model_names:
        if model_name in model_results:
            model_return, model_annual, model_drawdown, model_sharpe = calculate_metrics(model_results[model_name], model_dates[model_name])
            strategy_results_table = pd.concat([strategy_results_table, pd.DataFrame({
                'Strategy': [model_name],
                'TR(%)': [f"{model_return:.2f}"],
                'MDD(%)': [f"{model_drawdown:.2f}"],
                'SR': [f"{model_sharpe:.2f}"]
            })], ignore_index=True)

    # 计算集成策略的指标
    ensemble_return, ensemble_annual, ensemble_drawdown, ensemble_sharpe = calculate_metrics(ensemble_results['balance'], ensemble_results['dates'])
    strategy_results_table = pd.concat([strategy_results_table, pd.DataFrame({
        'Strategy': ['ensemble'],
        'TR(%)': [f"{ensemble_return:.2f}"],
        'MDD(%)': [f"{ensemble_drawdown:.2f}"],
        'SR': [f"{ensemble_sharpe:.2f}"]
    })], ignore_index=True)

    # 打印结果表格
    print(strategy_results_table.to_string(index=False))
    print("============================================================================================")

    # 在每一行的底部中间位置添加标题
    # 计算每行的垂直中心位置（在底部）
    row_height = 1.0 / 3  # 3行
    y_position = 1.0 - (row_idx + 1) * row_height + 0.01  # 在每行底部
    ax.text(
    0.5, -0.30,                 # 关键：y < 0，放在 x 轴下面
    index_titles[row_idx],
    transform=ax.transAxes,     # 使用子图坐标系
    ha='center',
    va='top',
    fontsize=18,
    fontweight='bold'
)

plt.tight_layout()
plt.subplots_adjust(hspace=0.5, wspace=0.3, bottom=0.10, top=0.96)
plt.savefig(f'/Users/root1/Documents/swufe/graduate_paper/figures/tickers/updown.png', dpi=500)
# plt.show()