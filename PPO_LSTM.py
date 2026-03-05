import torch
import torch.nn as nn
from torch.distributions import Categorical, kl_divergence
import numpy as np
import math

################################## set device ##################################
print("============================================================================================")
# set device to cpu or cuda
device = torch.device('cpu')
print("============================================================================================")


################################## PPO Policy ##################################
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
        self.masks = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]
        del self.masks[:]


class PositionalEncoding(nn.Module):
    """位置编码层，为序列中的每个位置添加唯一的编码"""

    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ActorCritic(nn.Module):
    def __init__(self, shape, action_dim):
        super(ActorCritic, self).__init__()

        # self.input_proj = nn.Linear(shape[1], 64)
        #
        # self.pos_encoder = PositionalEncoding(d_model=64, max_len=50)
        #
        # encoder_layer = nn.TransformerEncoderLayer(
        #     d_model=64,
        #     nhead=4,
        #     dim_feedforward=128,
        #     dropout=0.1,
        #     batch_first=True
        # )
        #
        # self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # self.gru1 = nn.GRU(shape[1], 64, num_layers=1, batch_first=True)
        # self.dropout1 = nn.Dropout(0.2)
        #
        # self.gru2 = nn.GRU(64, 64, num_layers=1, batch_first=True)
        # self.dropout2 = nn.Dropout(0.2)

        self.rnn = torch.nn.LSTM(
            input_size=shape[1],
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.actor = nn.Sequential(
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

        self.critic = nn.Sequential(
            nn.Linear(64, 1)
        )

    def forward(self):
        raise NotImplementedError

    def get_action_probs(self, state, mask):
        """获取动作概率分布，用于集成模型"""
        r_out, (h_n, h_c) = self.rnn(state.unsqueeze(0), None)
        out = r_out[:, -1, :].view(1, -1)
        
        action_probs = self.actor(out)
        s = mask.sum()
        l = ((action_probs * (1 - mask)).sum() / s)
        action_probs = (action_probs + l) * mask
        
        return action_probs.squeeze()  # 返回一维的概率分布

    def act(self, state, mask, if_train):
        r_out, (h_n, h_c) = self.rnn(state.unsqueeze(0), None)
        out = r_out[:, -1, :].view(1, -1)
        # x = self.input_proj(state.unsqueeze(0))
        # x = self.pos_encoder(x)
        # x = self.transformer_encoder(x)
        # out = x[:, -1, :].view(1, -1)

        # out, _ = self.gru1(state.unsqueeze(0))  # out: (batch_size, sequence_length, hidden_size)
        # out = self.dropout1(out)
        # out, _ = self.gru2(out)  # out: (batch_size, sequence_length, hidden_size)
        # out = self.dropout2(out)
        # out = out[:, -1, :].view(1, -1)

        action_probs = self.actor(out)
        s = mask.sum()
        l = ((action_probs * (1 - mask)).sum() / s)
        action_probs = (action_probs + l) * mask

        if if_train:
            dist = Categorical(action_probs)

            action = dist.sample()
            action_logprob = dist.log_prob(action)
            state_val = self.critic(out)

            return action.detach(), action_logprob.detach(), state_val.detach()
        else:
            max_index = torch.argmax(action_probs)
            return max_index

    def evaluate(self, state, action, masks):
        r_out, (h_n, h_c) = self.rnn(state, None)
        out = r_out[:, -1, :].squeeze()
        # x = self.input_proj(state)
        # x = self.pos_encoder(x)
        # x = self.transformer_encoder(x)
        # out = x[:, -1, :].squeeze()

        # out, _ = self.gru1(state)  # out: (batch_size, sequence_length, hidden_size)
        # out = self.dropout1(out)
        # out, _ = self.gru2(out)  # out: (batch_size, sequence_length, hidden_size)
        # out = self.dropout2(out)
        # out = out[:, -1, :].squeeze()

        action_probs = self.actor(out)
        s = masks.sum(dim=1)
        l = ((action_probs * (1 - masks)).sum(dim=1) / s).unsqueeze(1)
        action_probs = (action_probs + l) * masks
        dist = Categorical(action_probs)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(out)
        return action_logprobs, state_values, dist_entropy


class PPO_LSTM:
    def __init__(self, shape, action_dim, lr_rnn, lr_actor, lr_critic, gamma, K_epochs, eps_clip):

        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs

        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(shape, action_dim).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.rnn.parameters(), 'lr': lr_rnn},
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(shape, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()
        self.update_times = 0

    def select_action(self, state, mask, dev, if_train):

        if if_train:
            with torch.no_grad():
                state = torch.FloatTensor(state).to(dev)
                mask = mask.to(dev)
                action, action_logprob, state_val = self.policy_old.act(state, mask, if_train)
                return action, action_logprob, state_val
        else:
            with torch.no_grad():
                state = torch.FloatTensor(state).to(dev)
                mask = mask.to(dev)
                action = self.policy_old.act(state, mask, if_train)
                return action

    def get_action_probs(self, state, mask, dev):
        """获取动作概率分布，用于集成模型"""
        with torch.no_grad():
            state = torch.FloatTensor(state).to(dev)
            mask = mask.to(dev)
            action_probs = self.policy_old.get_action_probs(state, mask)
            return action_probs

    def update(self, batch_size, writer):
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(device)
        old_masks = torch.squeeze(torch.stack(self.buffer.masks, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(device)

        # calculate advantages
        advantages = rewards.detach() - old_state_values.detach()

        total_samples = old_states.size()[0]
        indices = np.arange(total_samples)
        
        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            np.random.shuffle(indices)
            index = 0
            while index < total_samples:
                self.update_times += 1
                batch_indices = indices[index:index + batch_size]
                if len(batch_indices) == 1:
                    break
                batch_old_states = old_states[batch_indices].to(device)
                batch_old_masks = old_masks[batch_indices].to(device)
                batch_old_actions = old_actions[batch_indices].to(device)
                batch_old_logprobs = old_logprobs[batch_indices].to(device)
                batch_advantages = advantages[batch_indices].to(device)
                batch_rewards = rewards[batch_indices].to(device)

                # Evaluating old actions and values
                logprobs, state_values, dist_entropy = self.policy.evaluate(batch_old_states, batch_old_actions,
                                                                            batch_old_masks)

                # match state_values tensor dimensions with rewards tensor
                state_values = torch.squeeze(state_values)

                # Finding the ratio (pi_theta / pi_theta__old)
                ratios = torch.exp(logprobs - batch_old_logprobs.detach())

                # Finding Surrogate Loss
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages

                # final loss of clipped objective PPO
                loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, batch_rewards) - 0.01 * dist_entropy

                # record loss
                # writer.add_scalar("episode/loss", torch.sum(loss).item(), self.update_times)

                # take gradient step
                self.optimizer.zero_grad()
                loss.mean().backward()
                self.optimizer.step()

                index += batch_size

        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
