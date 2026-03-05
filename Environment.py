import gym
import numpy as np
from gym import spaces
import enum
import random
import torch


class Actions(enum.Enum):
    hold = 0
    buy = 1
    sell = 2


class StockTradingEnv(gym.Env):
    def __init__(self,
                 df,
                 initial_amount,
                 state_space,  # [30, 8]
                 tickers
                 ):

        self.df = df
        self.initial_amount = initial_amount

        self.state_space = state_space
        self.action_space = spaces.Discrete(n=len(Actions))

        self.terminal = False

        self.day = 29
        self.tickers = tickers
        self.tic_idx = 0
        self.tic = self.tickers[self.tic_idx]
        self.end_total_asset = 0

        self.data = self.df.loc[(self.df.index >= self.day - 29) & (self.df.index <= self.day + 1)
                                & (self.df['tic'] == self.tic), :]
        self.shares = 0
        self.amount = self.initial_amount

        self.state = np.zeros(self.state_space)

        self.reward = 0
        self.trades = 0
        self.episode = 0
        self.real_ep_reward = 0

        self.buy_price = 0
        self.sell_price = 0
        self.daily_cum_rewards = 0
        
        self.trade_steps = 0
        self.max_trade_steps = 60
        self.holding_days = 0
        self.k1 = 0.1
        self.k2 = 0.05

    def reset(self):
        # initiate state
        self.reward = 0
        self.trades = 0
        self.real_ep_reward = 0
        self.daily_cum_rewards = 0
        self.shares = 0
        self.buy_price = 0
        self.sell_price = 0
        self.holding_days = 0
        self.terminal = False

        self.trade_steps = 0

        self.amount = self.initial_amount
        self.episode += 1

        self.tic_idx = random.randint(0, len(self.tickers) - 1)
        self.tic = self.tickers[self.tic_idx]  # 任选tic
        # while len(self.df[self.df["tic"] == self.tic]) < 90:  # 27+90+59
        #     self.tic_idx = random.randint(0, len(self.tickers) - 1)
        #     self.tic = self.tickers[self.tic_idx]

        self.day = random.randint(29, len(self.df[self.df["tic"] == self.tic]) - 61)  # 任选时间段
        # self.day = 29
        self.data = self.df.loc[(self.df.index >= self.day - 29) & (self.df.index <= self.day + 1)
                                & (self.df['tic'] == self.tic), :]

        self.state = self._initiate_state()

        return self.state

    def _initiate_state(self):

        state = self.data.iloc[:30, 2: 10].values

        return state.astype(np.float32)

    def _update_state(self):
        state = self._initiate_state()

        return state

    def action_mask(self):

        if self.shares != 0:
            mask = torch.tensor([1, 0, 1])

        else:
            mask = torch.tensor(([1, 1, 0]))

        return mask

    def step(self, action):
        self.trade_steps += 1

        if action == 1 and self.shares == 0:
            self.buy_price = self.data.iloc[30, 10]
            buy_num_shares = (self.amount // self.buy_price) 
            self.shares += buy_num_shares
            buy_amount = self.buy_price * buy_num_shares
            self.amount -= 1.0001 * buy_amount
            self.trades += 1

            self.reward = 0
            self.holding_days = 1

        elif action == 2 and self.shares != 0:
            self.sell_price = self.data.iloc[30, 10]
            sell_num_shares = self.shares  # all out
            sell_amount = self.sell_price * sell_num_shares
            self.amount += (sell_amount - 0.0001 * sell_amount)
            self.shares -= sell_num_shares
            self.trades += 1

            # # 计算每股收益率
            # ret = (self.sell_price - self.buy_price) / self.buy_price

            # 计算风险项
            # 1：最大回撤（只考虑买入→卖出期间）
            # # 计算期间股价序列
            # prices = self.data.iloc[30 - self.holding_days:31, 10].values

            # # 计算累计收益曲线（相对买入时）
            # cum_returns = prices / prices[0]

            # # 计算回撤序列
            # rolling_max = np.maximum.accumulate(cum_returns)
            # drawdowns = (rolling_max - cum_returns) / rolling_max

            # # 最大回撤
            # max_drawdown = np.max(drawdowns)

            # drawdown_penalty = - self.k1 * max_drawdown


            # # 2：收益标准差（买入→卖出期间日收益率标准差）
            # prices_during_hold = self.data.iloc[30 - self.holding_days:31, 10].values
            # if len(prices_during_hold) >= 2:
            #     returns = np.diff(prices_during_hold) / prices_during_hold[:-1]
            #     vol_penalty = - self.k2 * np.std(returns)
            # else:
            #     vol_penalty = 0

            # # 最终 reward
            # self.reward = ret + drawdown_penalty + vol_penalty

            self.reward = np.log(self.sell_price / self.buy_price)

        else:
            self.reward = 0
            if self.shares != 0:
                self.holding_days += 1

        end_cash = self.amount
        end_market_value = self.shares * self.data.iloc[30, 11]
        end_total_asset = end_cash + end_market_value
        self.daily_cum_rewards = end_total_asset - self.initial_amount

        # update next state
        self.day += 1

        if self.trade_steps >= self.max_trade_steps:
            self.terminal = True
        else:
            self.data = self.df.loc[(self.df.index >= self.day - 29) & (self.df.index <= self.day + 1)
                                    & (self.df['tic'] == self.tic), :]
            self.state = self._update_state()

        return self.state, self.reward, self.trades, self.terminal, self.daily_cum_rewards


class StockTradingEnv_test(gym.Env):
    def __init__(self,
                 df,
                 initial_amount,
                 state_space,  # [30, 8]
                 ):

        self.df = df
        self.initial_amount = initial_amount

        self.state_space = state_space
        self.action_space = spaces.Discrete(n=len(Actions))

        self.terminal = False

        self.day = 29
        self.end_total_asset = 0

        self.data = self.df.loc[(self.df.index >= self.day - 29) & (self.df.index <= self.day + 1), :]
        self.shares = 0
        self.amount = self.initial_amount

        self.state = np.zeros(self.state_space)

        self.trades = 0
        self.episode = 0
        self.real_ep_reward = 0

        self.buy_price = 0
        self.sell_price = 0
        self.daily_cum_rewards = 0

        self.shares = 0

    def reset(self):
        # initiate state
        self.trades = 0
        self.real_ep_reward = 0
        self.daily_cum_rewards = 0
        self.buy_price = 0
        self.sell_price = 0
        self.terminal = False

        self.amount = self.initial_amount
        self.episode += 1
        self.day = 29
        self.data = self.df.loc[(self.df.index >= self.day - 29) & (self.df.index <= self.day + 1), :]

        self.state = self._initiate_state()

        return self.state

    def _initiate_state(self):

        state = self.data.iloc[:30, 2: 10].values

        return state.astype(np.float32)

    def _update_state(self):
        state = self._initiate_state()

        return state

    def action_mask(self):

        if self.shares != 0:
            mask = torch.tensor([1, 0, 1])

        else:
            mask = torch.tensor(([1, 1, 0]))

        return mask

    def step(self, action):

        if action == 1 and self.shares == 0:
            self.buy_price = self.data.iloc[30, 10]
            buy_num_shares = (self.amount // self.buy_price)  # all in, 100的整数倍
            self.shares += buy_num_shares
            buy_amount = self.buy_price * buy_num_shares
            self.amount -= 1.001 * buy_amount
            self.trades += 1

        elif action == 2 and self.shares != 0:
            self.sell_price = self.data.iloc[30, 10]
            sell_num_shares = self.shares  # all out
            sell_amount = self.sell_price * sell_num_shares
            self.amount += (sell_amount - 0.001 * sell_amount)
            self.shares -= sell_num_shares
            self.trades += 1

        end_cash = self.amount
        end_market_value = self.shares * self.data.iloc[30, 11]
        end_total_asset = end_cash + end_market_value
        self.daily_cum_rewards = end_total_asset - self.initial_amount

        # update next state
        self.day += 1

        if self.day >= len(self.df) - 1:
            self.terminal = True
        else:
            self.data = self.df.loc[(self.df.index >= self.day - 29) & (self.df.index <= self.day + 1), :]
            self.state = self._update_state()

        return self.state, self.trades, self.terminal, self.daily_cum_rewards, self.day
