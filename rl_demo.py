import pygame
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import math

# 初始化pygame
pygame.init()

# 颜色定义
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 120, 255)
DARK_GREEN = (0, 100, 0)
YELLOW = (255, 255, 0)
PURPLE = (128, 0, 128)

# 游戏参数
CELL_SIZE = 20
GRID_WIDTH = 20
GRID_HEIGHT = 15
SCREEN_WIDTH = CELL_SIZE * GRID_WIDTH
SCREEN_HEIGHT = CELL_SIZE * GRID_HEIGHT
FPS = 60

# 方向常量
UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DQN(nn.Module):
    """深度Q网络"""

    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class ReplayMemory:
    """经验回放缓冲区"""

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class Snake:
    def __init__(self):
        self.reset()

    def reset(self):
        # 蛇初始位置在屏幕中央
        self.length = 3
        self.positions = [(GRID_WIDTH // 2, GRID_HEIGHT // 2)]
        # 初始化蛇身体
        for i in range(1, self.length):
            self.positions.append((self.positions[0][0], self.positions[0][1] + i))
        self.direction = UP
        self.score = 0
        self.is_alive = True
        self.steps_without_food = 0
        self.max_steps_without_food = GRID_WIDTH * GRID_HEIGHT * 2

    def get_head_position(self):
        return self.positions[0]

    def move(self):
        head_x, head_y = self.get_head_position()

        if self.direction == UP:
            new_position = (head_x, head_y - 1)
        elif self.direction == RIGHT:
            new_position = (head_x + 1, head_y)
        elif self.direction == DOWN:
            new_position = (head_x, head_y + 1)
        elif self.direction == LEFT:
            new_position = (head_x - 1, head_y)

        # 检查是否撞墙
        if (new_position[0] < 0 or new_position[0] >= GRID_WIDTH or
                new_position[1] < 0 or new_position[1] >= GRID_HEIGHT):
            self.is_alive = False
            return

        # 检查是否撞到自己
        if new_position in self.positions[1:]:
            self.is_alive = False
            return

        # 移动蛇
        self.positions.insert(0, new_position)
        if len(self.positions) > self.length:
            self.positions.pop()

        # 增加无食物的步数
        self.steps_without_food += 1
        if self.steps_without_food > self.max_steps_without_food:
            self.is_alive = False

    def change_direction(self, direction):
        # 防止直接反向移动
        if (direction == UP and self.direction != DOWN) or \
                (direction == DOWN and self.direction != UP) or \
                (direction == LEFT and self.direction != RIGHT) or \
                (direction == RIGHT and self.direction != LEFT):
            self.direction = direction

    def grow(self):
        self.length += 1
        self.score += 10
        self.steps_without_food = 0  # 重置无食物步数计数器


class Food:
    def __init__(self):
        self.position = (0, 0)
        self.randomize_position()

    def randomize_position(self):
        self.position = (random.randint(0, GRID_WIDTH - 1),
                         random.randint(0, GRID_HEIGHT - 1))

    def draw(self, surface):
        rect = pygame.Rect((self.position[0] * CELL_SIZE, self.position[1] * CELL_SIZE),
                           (CELL_SIZE, CELL_SIZE))
        pygame.draw.rect(surface, RED, rect)


class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.batch_size = 64
        self.memory = ReplayMemory(10000)
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = DQN(state_size, action_size).to(device)
        self.target_model = DQN(state_size, action_size).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.update_target_every = 100  # 每100步更新一次目标网络
        self.steps_done = 0
        self.update_target()

    def update_target(self):
        """更新目标网络权重"""
        self.target_model.load_state_dict(self.model.state_dict())

    def get_state(self, snake, food):
        """获取游戏状态"""
        head_x, head_y = snake.get_head_position()
        food_x, food_y = food.position

        # 危险方向（墙壁或自身）
        danger_up = (head_y == 0) or ((head_x, head_y - 1) in snake.positions)
        danger_right = (head_x == GRID_WIDTH - 1) or ((head_x + 1, head_y) in snake.positions)
        danger_down = (head_y == GRID_HEIGHT - 1) or ((head_x, head_y + 1) in snake.positions)
        danger_left = (head_x == 0) or ((head_x - 1, head_y) in snake.positions)

        # 当前方向
        dir_up = snake.direction == UP
        dir_right = snake.direction == RIGHT
        dir_down = snake.direction == DOWN
        dir_left = snake.direction == LEFT

        # 食物相对位置
        food_up = food_y < head_y
        food_right = food_x > head_x
        food_down = food_y > head_y
        food_left = food_x < head_x

        # 转换为numpy数组
        state = np.array([
            danger_up, danger_right, danger_down, danger_left,
            dir_up, dir_right, dir_down, dir_left,
            food_up, food_right, food_down, food_left
        ], dtype=int)

        return torch.FloatTensor(state).to(device)

    def act(self, state):
        """根据状态选择动作"""
        self.steps_done += 1

        # 每隔一定步数更新目标网络
        if self.steps_done % self.update_target_every == 0:
            self.update_target()

        # 探索：随机选择动作
        if random.random() <= self.epsilon:
            return random.randrange(self.action_size)

        # 利用：选择Q值最高的动作
        with torch.no_grad():
            q_values = self.model(state.unsqueeze(0))
            return torch.argmax(q_values).item()

    def remember(self, state, action, reward, next_state, done):
        """存储经验到记忆库"""
        self.memory.push(state, action, reward, next_state, done)

    def replay(self):
        """从记忆库中采样并训练"""
        if len(self.memory) < self.batch_size:
            return

        # 从记忆库中采样
        batch = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # 转换为张量
        states = torch.stack(states)
        actions = torch.LongTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).to(device)
        next_states = torch.stack(next_states)
        dones = torch.BoolTensor(dones).to(device)

        # 计算当前Q值
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))

        # 计算目标Q值
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)

        # 计算损失
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 衰减探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)

    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']


class Game:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption('贪食蛇 - 深度Q学习 (PyTorch)')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('arial', 16)
        self.big_font = pygame.font.SysFont('arial', 30)

        self.snake = Snake()
        self.food = Food()
        self.state_size = 12  # 状态向量的大小
        self.action_size = 4  # 动作数量
        self.agent = DQNAgent(self.state_size, self.action_size)

        self.episodes = 0
        self.max_score = 0
        self.total_score = 0
        self.fast_mode = False
        self.training_mode = True

    def draw_grid(self):
        # 只在非快速模式下绘制网格
        if not self.fast_mode:
            for x in range(0, SCREEN_WIDTH, CELL_SIZE):
                pygame.draw.line(self.screen, DARK_GREEN, (x, 0), (x, SCREEN_HEIGHT))
            for y in range(0, SCREEN_HEIGHT, CELL_SIZE):
                pygame.draw.line(self.screen, DARK_GREEN, (0, y), (SCREEN_WIDTH, y))

    def draw_snake(self):
        for i, pos in enumerate(self.snake.positions):
            color = GREEN if i == 0 else BLUE  # 蛇头绿色，蛇身蓝色
            rect = pygame.Rect((pos[0] * CELL_SIZE, pos[1] * CELL_SIZE), (CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(self.screen, color, rect)
            if not self.fast_mode:
                pygame.draw.rect(self.screen, DARK_GREEN, rect, 1)

    def draw_score(self):
        score_text = self.font.render(f'分数: {self.snake.score}', True, WHITE)
        episode_text = self.font.render(f'训练轮次: {self.episodes}', True, WHITE)
        max_score_text = self.font.render(f'最高分: {self.max_score}', True, WHITE)
        avg_score_text = self.font.render(f'平均分: {self.total_score // max(1, self.episodes)}', True, WHITE)
        exploration_text = self.font.render(f'探索率: {self.agent.epsilon:.3f}', True, WHITE)
        mode_text = self.font.render(f'模式: {"训练" if self.training_mode else "测试"}', True, WHITE)

        self.screen.blit(score_text, (5, 5))
        self.screen.blit(episode_text, (5, 25))
        self.screen.blit(max_score_text, (5, 45))
        self.screen.blit(avg_score_text, (5, 65))
        self.screen.blit(exploration_text, (5, 85))
        self.screen.blit(mode_text, (5, 105))

    def get_reward(self, old_state, new_state):
        head_x, head_y = self.snake.get_head_position()
        food_x, food_y = self.food.position

        # 如果吃到食物，给予正奖励
        if head_x == food_x and head_y == food_y:
            return 20

        # 如果死亡，给予负奖励
        if not self.snake.is_alive:
            return -20

        # 计算与食物的曼哈顿距离
        old_head_x, old_head_y = self.snake.positions[0] if len(self.snake.positions) > 1 else (0, 0)
        old_dist = abs(old_head_x - food_x) + abs(old_head_y - food_y)
        new_dist = abs(head_x - food_x) + abs(head_y - food_y)

        # 如果更接近食物，给予小正奖励
        if new_dist < old_dist:
            return 1
        # 如果更远离食物，给予小负奖励
        elif new_dist > old_dist:
            return -1
        else:
            return -0.1  # 小惩罚鼓励移动

    def reset_game(self):
        self.snake.reset()
        self.food.randomize_position()
        # 确保食物不会出现在蛇身上
        while self.food.position in self.snake.positions:
            self.food.randomize_position()

        self.episodes += 1
        self.total_score += self.snake.score
        self.max_score = max(self.max_score, self.snake.score)

    def run(self):
        running = True
        paused = False

        # 主游戏循环
        while running:
            # 处理事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        self.reset_game()
                    elif event.key == pygame.K_UP:
                        self.snake.change_direction(UP)
                    elif event.key == pygame.K_RIGHT:
                        self.snake.change_direction(RIGHT)
                    elif event.key == pygame.K_DOWN:
                        self.snake.change_direction(DOWN)
                    elif event.key == pygame.K_LEFT:
                        self.snake.change_direction(LEFT)
                    elif event.key == pygame.K_f:
                        self.fast_mode = not self.fast_mode
                    elif event.key == pygame.K_t:
                        self.training_mode = not self.training_mode
                    elif event.key == pygame.K_s:
                        self.agent.save('snake_dqn.pth')
                        print("模型已保存")
                    elif event.key == pygame.K_l:
                        self.agent.load('snake_dqn.pth')
                        print("模型已加载")

            if not paused:
                # 获取当前状态
                state = self.agent.get_state(self.snake, self.food)

                # 代理选择动作
                if self.training_mode:
                    action = self.agent.act(state)
                    self.snake.change_direction(action)

                # 保存移动前的状态
                old_state = state

                # 移动蛇
                self.snake.move()

                # 检查是否吃到食物
                if self.snake.get_head_position() == self.food.position:
                    self.snake.grow()
                    self.food.randomize_position()
                    # 确保食物不会出现在蛇身上
                    while self.food.position in self.snake.positions:
                        self.food.randomize_position()

                # 获取新状态和奖励
                next_state = self.agent.get_state(self.snake, self.food)
                reward = self.get_reward(old_state, next_state)
                done = not self.snake.is_alive

                # 存储经验并训练
                if self.training_mode:
                    self.agent.remember(state, action, reward, next_state, done)
                    self.agent.replay()

                # 如果蛇死亡，重置游戏
                if not self.snake.is_alive:
                    self.reset_game()

            # 绘制游戏
            self.screen.fill(BLACK)
            self.draw_grid()
            self.draw_snake()
            self.food.draw(self.screen)
            self.draw_score()

            if paused:
                pause_text = self.big_font.render('已暂停', True, YELLOW)
                self.screen.blit(pause_text, (SCREEN_WIDTH // 2 - 50, SCREEN_HEIGHT // 2 - 20))

            if self.fast_mode:
                fast_text = self.font.render('快速模式', True, YELLOW)
                self.screen.blit(fast_text, (SCREEN_WIDTH - 100, 5))

            if not self.training_mode:
                manual_text = self.font.render('手动控制', True, YELLOW)
                self.screen.blit(manual_text, (SCREEN_WIDTH - 100, 25))

            pygame.display.update()
            self.clock.tick(FPS)

        pygame.quit()


if __name__ == "__main__":
    game = Game()
    game.run()