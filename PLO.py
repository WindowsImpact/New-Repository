import numpy as np
import time
from scipy.special import gamma

def PLO(pop, Max_iteration, lb, ub, dim, fobj):
    start_time = time.time()

    # 初始化
    FEs = 0
    it = 1
    fitness = np.inf * np.ones(pop)
    fitness_new = np.inf * np.ones(pop)

    X = initialization(pop, dim, ub, lb)
    V = np.ones((pop, dim))
    X_new = np.zeros((pop, dim))

    for i in range(pop):
        fitness[i] = fobj(X[i, :])
        FEs += 1

    # 排序并保存最佳位置和分数
    SortOrder = np.argsort(fitness)
    X = X[SortOrder, :]
    Best_pos = X[0, :]
    Best_score = fitness[0]

    curve = []  # 收敛曲线
    curve.append(Best_score)

    # 主循环
    while FEs <= Max_iteration:

        X_sum = np.sum(X, axis=0)
        X_mean = X_sum / pop
        w1 = tansig((FEs / Max_iteration)**4)
        w2 = np.exp(-(2 * FEs / Max_iteration)**3)

        for i in range(pop):
            a = np.random.rand() / 2 + 1
            V[i, :] = np.exp((1 - a) / 100 * FEs)
            LS = V[i, :]

            # 生成随机向量并确保维度匹配
            random_vector = lb + np.random.rand(1, dim) * (ub - lb)
            GS = levy(dim) * (X_mean - X[i, :] + random_vector / 2)
            X_new[i, :] = X[i, :] + (w1 * LS + w2 * GS) * np.random.rand(1, dim)

        E = np.sqrt(FEs / Max_iteration)
        A = np.random.permutation(pop)
        for i in range(pop):
            for j in range(dim):
                if (np.random.rand() < 0.05) and (np.random.rand() < E):
                    X_new[i, j] = X[i, j] + np.sin(np.random.rand() * np.pi) * (X[i, j] - X[A[i], j])

            # 处理边界情况
            Flag4ub = X_new[i, :] > ub
            Flag4lb = X_new[i, :] < lb
            X_new[i, :] = np.where(Flag4ub, ub, X_new[i, :])
            X_new[i, :] = np.where(Flag4lb, lb, X_new[i, :])

            # 计算新的适应度
            fitness_new[i] = fobj(X_new[i, :])
            FEs += 1
            if fitness_new[i] < fitness[i]:
                X[i, :] = X_new[i, :]
                fitness[i] = fitness_new[i]

        # 排序并更新最优解
        SortOrder = np.argsort(fitness)
        X = X[SortOrder, :]
        if fitness[0] < Best_score:
            Best_pos = X[0, :]
            Best_score = fitness[0]

        it += 1
        curve.append(Best_score)

    end_time = time.time()
    print(f"Optimization finished in {end_time - start_time:.2f} seconds")
    return Best_score, Best_pos, curve


def initialization(pop, dim, ub, lb):
    return lb + np.random.rand(pop, dim) * (ub - lb)


def levy(d):
    beta = 1.5
    sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
    u = np.random.randn(1, d) * sigma
    v = np.random.randn(1, d)
    step = u / np.abs(v)**(1 / beta)
    return step.flatten()  # 确保返回的是行向量


def tansig(x):
    return 2 / (1 + np.exp(-2 * x)) - 1
