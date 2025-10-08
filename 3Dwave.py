import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from scipy import sparse
import scipy as sp

pi = np.pi


## u_{i-1}-2u_{i}+u_{i+1}，即delta2(x)
def delta2(x):
    a = np.array(x)
    return a[0:-2] - 2 * a[1:-1] + a[2:]


## (u_{i-1}+10u_{i}+u_{i+1})/12,即1+delta2(x)/12
def compact(x):
    a = np.array(x)
    return (a[0:-2] + 10 * a[1:-1] + a[2:]) / 12


## 5个点计算二阶导数的pade四阶逼近
def pade(x, h):
    a = np.array(x)
    return (-a[:, 0:-4] + 16 * a[:, 1:-3] - 30 * a[:, 2:-2] + 16 * a[:, 3:-1] - a[:, 4:]) / (12 * h ** 2)




def wave3D(Nh,Mt,theta1):
    N = Nh
    h = pi / N  ###为了简单方便 两个轴的空间步长设置一样
    x = np.arange(0, pi + 1e-15, h)  ##坐标范围
    y = np.arange(0, pi + 1e-15, h)  ##坐标范围
    z = np.arange(0, pi + 1e-15, h)  ##坐标范围
    Y, Z, X = np.meshgrid(y, z, x)  ###定义网格，三维情况顺序居然有问题,不清楚怎么回事
    M = Mt
    tau = 1 / M  ###时间步长
    t = np.arange(0, 1 + 1e-15, tau)  ##坐标范围

    theta = theta1 ##权重

    ### 解的四维数组
    res = np.zeros((len(t), len(z), len(y), len(x)))
    rho = np.zeros((len(z), len(y), len(x)))  ##ρ矩阵

    ###边界单侧四阶逼近计算二阶导数
    def boundyy(x, h):
        a_1 = 4 * x[:, 0] - 6 * x[:, 1] + 4 * x[:, 2] - x[:, 3]
        a_2 = 4 * a_1 - 6 * x[:, 0] + 4 * x[:, 1] - x[:, 2]
        x = np.column_stack((a_2, np.column_stack((a_1, x))))
        aN1 = 4 * x[:, -1] - 6 * x[:, -2] + 4 * x[:, -3] - x[:, -4]
        aN2 = 4 * aN1 - 6 * x[:, -1] + 4 * x[:, -2] - x[:, -3]
        x = np.column_stack((np.column_stack((x, aN1)), aN2))
        return pade(x, h)

    def yydown(x, h):
        a_1 = 4 * x[:, 0, :] - 6 * x[:, 1, :] + 4 * x[:, 2, :] - x[:, 3, :]
        a_2 = 4 * a_1 - 6 * x[:, 0, :] + 4 * x[:, 1, :] - x[:, 2, :]
        aa = (-a_2 + 16 * a_1 - 30 * x[:, 0, :] + 16 * x[:, 1, :] - x[:, 2, :]) / (12 * h ** 2)
        return aa

    def yyup(x, h):
        a_1 = 4 * x[:, -1, :] - 6 * x[:, -2, :] + 4 * x[:, -3, :] - x[:, -4, :]
        a_2 = 4 * a_1 - 6 * x[:, -1, :] + 4 * x[:, -2, :] - x[:, -3, :]
        aa = (-a_2 + 16 * a_1 - 30 * x[:, -1, :] + 16 * x[:, -2, :] - x[:, -3, :]) / (12 * h ** 2)
        return aa


    #########################自定义部分################################
    ##定义a，b,c
    def a(x, y, z):
        return  1+x+y+z

    def b(x, y, z):
        return  1+x**2+y**2+z**2

    def c(x, y, z):
        return 1+np.sqrt(x**2+y**2+z**2)

    ## 定义α和β和γ
    alpha = a(X, Y, Z) * tau ** 2 / (h ** 2)
    beta = b(X, Y, Z) * tau ** 2 / (h ** 2)
    gamma = c(X, Y, Z) * tau ** 2 / (h ** 2)


    ##初值
    def g(x, y, z):
        return np.cos(x) * np.cos(y) * np.cos(z)

    ##初始速度
    def g_(x, y, z):
        return 0


    ##u(0,y,z,t)
    def g1(y, z, t):
        return np.cos(t) * np.cos(z) * np.cos(y)


    ##uzz(0,y,z,t)
    def g1zz(y, z, t):
        return -np.cos(t) * np.cos(z) * np.cos(y)


    ##u(pi,y,z,t)
    def g2(y, z, t):
        return -np.cos(t) * np.cos(z) * np.cos(y)


    ##uzz(pi,y,z,t)
    def g2zz(y, z, t):
        return np.cos(t) * np.cos(z) * np.cos(y)


    ##u(x,0,z,t)
    def g3(x, z, t):
        return np.cos(t) * np.cos(z) * np.cos(x)


    ##uzz(x,0,z,t)
    def g3zz(x, z, t):
        return -np.cos(t) * np.cos(z) * np.cos(x)


    ##u(x,y,0,t)
    def g4(x, z, t):
        return -np.cos(t) * np.cos(z) * np.cos(x)


    ##uzz(x,pi,z,t)
    def g4zz(x, z, t):
        return np.cos(t) * np.cos(z) * np.cos(x)


    ##u(x,y,pi,t)
    def g5(x, y, t):
        return np.cos(t) * np.cos(y) * np.cos(x)


    def g5tt(x, y, t):
        return -np.cos(t) * np.cos(y) * np.cos(x)


    def g5xx(x, y, t):
        return -np.cos(t) * np.cos(y) * np.cos(x)


    def g5yy(x, y, t):
        return -np.cos(t) * np.cos(y) * np.cos(x)


    ##u(x,pi,z,t)
    def g6(x, y, t):
        return -np.cos(t) * np.cos(y) * np.cos(x)


    def g6tt(x, y, t):
        return np.cos(t) * np.cos(y) * np.cos(x)


    def g6xx(x, y, t):
        return np.cos(t) * np.cos(y) * np.cos(x)


    def g6yy(x, y, t):
        return np.cos(t) * np.cos(y) * np.cos(x)


    ##定义utt
    def utt(x, y, z, t):
        return -np.cos(t) * np.cos(x) * np.cos(y) * np.cos(z)


    ##定义uxx
    def uxx(x, y, z, t):
        return -np.cos(t) * np.cos(x) * np.cos(y) * np.cos(z)


    ##定义uyy
    def uyy(x, y, z, t):
        return -np.cos(t) * np.cos(x) * np.cos(y) * np.cos(z)


    ##定义uyy
    def uzz(x, y, z, t):
        return -np.cos(t) * np.cos(x) * np.cos(y) * np.cos(z)


    ##源项函数s
    def ss(x, y, z, t):
        return utt(x, y, z, t) - a(x, y, z) * uxx(x, y, z, t) - b(x, y, z) * uyy(x, y, z, t) - c(x, y, z) * uzz(x, y, z, t)


    ## 定义源项s
    s = np.zeros((len(t), len(z), len(y), len(x)))
    for i, tt in enumerate(t):
        s[i, :, :, :] = ss(X, Y, Z, tt)


    ##源项函数在0时刻对t的导数
    def ss_t(x, y, z):
        res = np.sin(0) * np.cos(x) * np.cos(y) * np.cos(z) - a(x, y, z) * np.sin(0) * np.cos(x) * np.cos(y) * np.cos(z) \
              - b(x, y, z) * np.sin(0) * np.cos(x) * np.cos(y) * np.cos(z) \
              - c(x, y, z) * np.sin(0) * np.cos(x) * np.cos(y) * np.cos(z)
        return res


    rho = ss_t(X, Y, Z)

    #########################自定义部分################################


    #################以下是已经封装好的算法
    ##初值条件
    u_0 = g(X, Y, Z)  ##初值
    res[0, :, :, :] = u_0

    #########把笛卡尔积定义好
    ###固定x
    Yx, Zx = np.meshgrid(y, z)
    ###固定y
    Xy, Zy = np.meshgrid(x, z)
    ###固定z
    Xz, Yz = np.meshgrid(x, y)

    ##边界条件 都是狄利克雷边界
    for i, tt in enumerate(t):
        res[i, :, :, 0] = g1(Yx, Zx, tt)  ##x左边界
        res[i, :, :, -1] = g2(Yx, Zx, tt)  ##x右边界
        res[i, :, 0, :] = g3(Xy, Zy, tt)  ##y=0
        res[i, :, -1, :] = g4(Xy, Zy, tt)  ##y=pi
        res[i, 0, :, :] = g5(Xz, Yz, tt)  ##z=0
        res[i, -1, :, :] = g6(Xz, Yz, tt)  ##z=pi

    ###初始化ubar和ubarbar
    ubar = np.zeros((len(z), len(y), len(x)))
    ubarbar = np.zeros((len(z), len(y), len(x)))

    ###############################第一层的计算#############
    ##计算ubarbar边界
    ubarbar[:, :, 0] = res[1, :, :, 0] - 1 / 2 * h ** 2 * gamma[:, :, 0] * g1zz(Yx, Zx, tau)  ##x=0
    ubarbar[:, :, -1] = res[1, :, :, -1] - 1 / 2 * h ** 2 * gamma[:, :, -1] * g2zz(Yx, Zx, tau)  ##x=pi
    ubarbar[:, 0, :] = res[1, :, 0, :] - 1 / 2 * h ** 2 * gamma[:, 0, :] * g3zz(Xy, Zy, tau)  ##y=0
    ubarbar[:, -1, :] = res[1, :, -1, :] - 1 / 2 * h ** 2 * gamma[:, -1, :] * g4zz(Xy, Zy, tau)  # y=pi
    ##计算ubar边界
    ubar[:, :, 0] = ubarbar[:, :, 0] - 1 / 2 * h ** 2 * beta[:, :, 0] * boundyy(ubarbar[:, :, 0], h)  ##x=0
    ubar[:, :, -1] = ubarbar[:, :, -1] - 1 / 2 * h ** 2 * beta[:, :, -1] * boundyy(ubarbar[:, :, -1], h)  # x=pi

    ##右端简记为F
    F = res[0] + tau * g_(X, Y, Z) - tau ** 3 * rho + tau ** 2 / 2 * s[1]
    ######## 求解ubar
    for k in range(len(z)):
        for j in range(len(y)):
            ##计算右端项b
            bb = compact(F[k, j, :] / alpha[k, j, :])
            bb[0] = bb[0] - ubar[k, j, 0] * (1 / (12 * alpha[k, j, 0]) - 1 / 2)
            bb[-1] = bb[-1] - ubar[k, j, -1] * (1 / (12 * alpha[k, j, -1]) - 1 / 2)
            ##定义三对角矩阵
            a1 = np.array([1 / (12 * alpha[k, j, l]) - 1 / 2 for l in range(2, len(x) - 1 + 1)])  ###偏移量为1
            a2 = np.array([10 / (12 * alpha[k, j, l]) + 1 for l in range(1, len(x) - 2 + 1)])  ###偏移量为0
            a3 = np.array([1 / (12 * alpha[k, j, l]) - 1 / 2 for l in range(1, len(x) - 2 + 1)])  ###偏移量为-1
            D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
            D = sparse.csc_matrix(D)
            ##求解三对角系统
            ubar[k, j, 1:-1] = sparse.linalg.spsolve(D, bb)

    ######## 求解ubarbar
    for k in range(len(z)):
        for j in range(len(x)):
            ##计算右端项b
            bb = compact(ubar[k, :, j] / beta[k, :, j])
            bb[0] = bb[0] - ubarbar[k, 0, j] * (1 / (12 * beta[k, 0, j]) - 1 / 2)
            bb[-1] = bb[-1] - ubarbar[k, -1, j] * (1 / (12 * beta[k, -1, j]) - 1 / 2)
            ##定义三对角矩阵
            a1 = np.array([1 / (12 * beta[k, l, j]) - 1 / 2 for l in range(2, len(y) - 1 + 1)])  ###偏移量为1
            a2 = np.array([10 / (12 * beta[k, l, j]) + 1 for l in range(1, len(y) - 2 + 1)])  ###偏移量为0
            a3 = np.array([1 / (12 * beta[k, l, j]) - 1 / 2 for l in range(1, len(y) - 2 + 1)])  ###偏移量为-1
            D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(y) - 2, len(y) - 2))
            D = sparse.csc_matrix(D)
            ##求解三对角系统
            ubarbar[k, 1:-1, j] = sparse.linalg.spsolve(D, bb)

    ######## 求解u^{1}
    for k in range(1, len(y) - 1):
        for j in range(1, len(x) - 1):
            ##计算右端项b
            bb = compact(ubarbar[:, k, j] / gamma[:, k, j])
            bb[0] = bb[0] - res[1, 0, k, j] * (1 / (12 * gamma[0, k, j]) - 1 / 2)
            bb[-1] = bb[-1] - res[1, -1, k, j] * (1 / (12 * gamma[-1, k, j]) - 1 / 2)
            ##定义三对角矩阵
            a1 = np.array([1 / (12 * gamma[l, k, j]) - 1 / 2 for l in range(2, len(z) - 1 + 1)])  ###偏移量为1
            a2 = np.array([10 / (12 * gamma[l, k, j]) + 1 for l in range(1, len(z) - 2 + 1)])  ###偏移量为0
            a3 = np.array([1 / (12 * gamma[l, k, j]) - 1 / 2 for l in range(1, len(z) - 2 + 1)])  ###偏移量为-1
            D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(z) - 2, len(z) - 2))
            D = sparse.csc_matrix(D)
            ##求解三对角系统
            res[1, 1:-1, k, j] = sparse.linalg.spsolve(D, bb)
    ##################################第一层的计算#############


    ######################第n+1层的计算#############
    ###初始化ubar和ubarbar
    ustarstar = np.zeros((len(z), len(y), len(x)))
    ustar = np.zeros((len(z), len(y), len(x)))
    uww_G = np.zeros((len(z), len(y), len(x)))
    uw_B = np.zeros((len(z), len(y), len(x)))
    uwstarstar_G = np.zeros((len(z), len(y), len(x)))
    uwstar_B = np.zeros((len(z), len(y), len(x)))

    # i=1;tt=tau
    for i, tt in enumerate(t):
        if 1 <= i < len(t) - 1:
            ##计算ustarstar边界
            ustarstar[:, :, 0] = res[i + 1, :, :, 0] - theta * h ** 2 * gamma[:, :, 0] * g1zz(Yx, Zx, tt + tau)  ##x=0
            ustarstar[:, :, -1] = res[i + 1, :, :, -1] - theta * h ** 2 * gamma[:, :, -1] * g2zz(Yx, Zx, tt + tau)  ##x=pi
            ustarstar[:, 0, :] = res[i + 1, :, 0, :] - theta * h ** 2 * gamma[:, 0, :] * g3zz(Xy, Zy, tt + tau)  ##y=0
            ustarstar[:, -1, :] = res[i + 1, :, -1, :] - theta * h ** 2 * gamma[:, -1, :] * g4zz(Xy, Zy, tt + tau)  # y=pi
            ##计算ustar边界
            ustar[:, :, 0] = ustarstar[:, :, 0] - theta * h ** 2 * beta[:, :, 0] * boundyy(ustarstar[:, :, 0], h)  ##x=0
            ustar[:, :, -1] = ustarstar[:, :, -1] - theta * h ** 2 * beta[:, :, -1] * boundyy(ustarstar[:, :, -1],h)  # x=pi

            ##计算uwanwan_Gamma边界
            uww_G[0, :, :] = (res[i, 0, :, :] + (1 - 2 * theta) / 2 * h ** 2 * gamma[0, :, :] *
                              (g5tt(Xz, Yz, tt) - a(Xz, Yz, 0) * g5xx(Xz, Yz, tt) - b(Xz, Yz, 0) * g5yy(Xz, Yz, tt)
                               - s[i, 0, :, :]) / c(Xz, Yz, 0)) / gamma[0, :, :]  ##z=0

            uww_G[-1, :, :] = (res[i, -1, :, :] + (1 - 2 * theta) / 2 * h ** 2 * gamma[-1, :, :] *
                               (g6tt(Xz, Yz, tt) - a(Xz, Yz, pi) * g6xx(Xz, Yz, tt) - b(Xz, Yz, pi) * g6yy(Xz, Yz, tt)
                                - s[i, -1, :, :]) / c(Xz, Yz, pi)) / gamma[-1, :, :]  ##z=pi
            ###求解uww_G
            for k in range(len(y)):
                for j in range(len(x)):
                    ##计算右端项b
                    bb = compact(res[i, :, k, j] / gamma[:, k, j]) + (1 - 2 * theta) / 2 * delta2(res[i, :, k, j])
                    bb[0] = bb[0] - uww_G[0, k, j] / 12
                    bb[-1] = bb[-1] - uww_G[-1, k, j] / 12
                    ##定义三对角矩阵
                    a1 = (1 / 12) * np.ones(len(z) - 3)  ###偏移量为1
                    a2 = (10 / 12) * np.ones(len(z) - 2)  ###偏移量为0
                    D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(z) - 2, len(z) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    uww_G[1:-1, k, j] = sparse.linalg.spsolve(D, bb)
            uww = uww_G * gamma

            ###计算uwan的边界
            uw_B[:, 0, :] = (uww[:, 0, :] + (1 - 2 * theta) / 2 * h ** 2 * beta[:, 0, :] * yydown(uww, h)) / beta[:, 0,:]  # y=0
            uw_B[:, -1, :] = (uww[:, -1, :] + (1 - 2 * theta) / 2 * h ** 2 * beta[:, -1, :] * yyup(uww, h)) / beta[:, -1,:]  # y=pi
            ###求解uw_B
            for k in range(len(z)):
                for j in range(len(x)):
                    ##计算右端项b
                    bb = compact(uww[k, :, j] / beta[k, :, j]) + (1 - 2 * theta) / 2 * delta2(uww[k, :, j])
                    bb[0] = bb[0] - uw_B[k, 0, j] / 12
                    bb[-1] = bb[-1] - uw_B[k, -1, j] / 12
                    ##定义三对角矩阵
                    a1 = (1 / 12) * np.ones(len(y) - 3)  ###偏移量为1
                    a2 = (10 / 12) * np.ones(len(y) - 2)  ###偏移量为0
                    D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(y) - 2, len(y) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    uw_B[k, 1:-1, j] = sparse.linalg.spsolve(D, bb)
            uw = uw_B * beta

            ##计算uwanstarstar_Gamma边界
            uwstarstar_G[0, :, :] = (res[i - 1, 0, :, :] - theta * h ** 2 * gamma[0, :, :] *
                                     (g5tt(Xz, Yz, tt - tau) - a(Xz, Yz, 0) * g5xx(Xz, Yz, tt - tau) - b(Xz, Yz, 0) * g5yy(Xz, Yz, tt - tau)
                                      - s[i - 1, 0, :, :]) / c(Xz, Yz, 0)) / gamma[0, :, :]  ##z=0

            uwstarstar_G[-1, :, :] = (res[i - 1, -1, :, :] - theta ** h ** 2 * gamma[-1, :, :] *
                                      (g6tt(Xz, Yz, tt - tau) - a(Xz, Yz, pi) * g6xx(Xz, Yz, tt - tau) - b(Xz, Yz, pi) * g6yy(Xz, Yz, tt - tau)
                                       - s[i - 1, -1, :, :]) / c(Xz, Yz, pi)) / gamma[-1, :, :]  ##z=pi
            ###求解uwanstarstar_G
            for k in range(len(y)):
                for j in range(len(x)):
                    ##计算右端项b
                    bb = compact(res[i - 1, :, k, j] / gamma[:, k, j]) - theta * delta2(res[i - 1, :, k, j])
                    bb[0] = bb[0] - uwstarstar_G[0, k, j] / 12
                    bb[-1] = bb[-1] - uwstarstar_G[-1, k, j] / 12
                    ##定义三对角矩阵
                    a1 = (1 / 12) * np.ones(len(z) - 3)  ###偏移量为1
                    a2 = (10 / 12) * np.ones(len(z) - 2)  ###偏移量为0
                    D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(z) - 2, len(z) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    uwstarstar_G[1:-1, k, j] = sparse.linalg.spsolve(D, bb)
            uwstarstar = uwstarstar_G * gamma

            ###计算uwstar_B的边界
            uwstar_B[:, 0, :] = (uwstarstar[:, 0, :] - theta * h ** 2 * beta[:, 0, :] * yydown(uwstarstar, h)) / beta[:, 0,:]  # y=0
            uwstar_B[:, -1, :] = (uwstarstar[:, -1, :] - theta * h ** 2 * beta[:, -1, :] * yyup(uwstarstar, h)) / beta[:,-1, :]  # y=pi
            ###求解uwstar_B
            for k in range(len(z)):
                for j in range(len(x)):
                    ##计算右端项b
                    bb = compact(uwstarstar[k, :, j] / beta[k, :, j]) - theta * delta2(uwstarstar[k, :, j])
                    bb[0] = bb[0] - uwstar_B[k, 0, j] / 12
                    bb[-1] = bb[-1] - uwstar_B[k, -1, j] / 12
                    ##定义三对角矩阵
                    a1 = (1 / 12) * np.ones(len(y) - 3)  ###偏移量为1
                    a2 = (10 / 12) * np.ones(len(y) - 2)  ###偏移量为0
                    D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(y) - 2, len(y) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    uwstar_B[k, 1:-1, j] = sparse.linalg.spsolve(D, bb)
            uwstar = uwstar_B * beta

            ###求解ustar
            for k in range(len(z)):
                for j in range(len(y)):
                    ##计算右端项b
                    bb = 2 * compact(uw[k, j, :] / alpha[k, j, :]) + (1 - 2 * theta) * delta2(uw[k, j, :]) \
                         - compact(uwstar[k, j, :] / alpha[k, j, :]) + theta * delta2(uwstar[k, j, :]) \
                         + compact(tau ** 2 * (theta * s[i + 1, k, j, :] + (1 - 2 * theta) * s[i, k, j, :] + theta * s[i - 1, k, j,:]) / alpha[k, j, :])
                    bb[0] = bb[0] - ustar[k, j, 0] * (1 / (12 * alpha[k, j, 0]) - theta)
                    bb[-1] = bb[-1] - ustar[k, j, -1] * (1 / (12 * alpha[k, j, -1]) - theta)
                    ##定义三对角矩阵
                    a1 = np.array([1 / (12 * alpha[k, j, l]) - theta for l in range(2, len(x) - 1 + 1)])  ###偏移量为1
                    a2 = np.array([10 / (12 * alpha[k, j, l]) + 2 * theta for l in range(1, len(x) - 2 + 1)])  ###偏移量为0
                    a3 = np.array([1 / (12 * alpha[k, j, l]) - theta for l in range(1, len(x) - 2 + 1)])  ###偏移量为-1
                    D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    ustar[k, j, 1:-1] = sparse.linalg.spsolve(D, bb)

            ###求解ustarstar
            for k in range(len(z)):
                for j in range(len(x)):
                    ##计算右端项b
                    bb = compact(ustar[k, :, j] / beta[k, :, j])
                    bb[0] = bb[0] - ustarstar[k, 0, j] * (1 / (12 * beta[k, 0, j]) - theta)
                    bb[-1] = bb[-1] - ustarstar[k, -1, j] * (1 / (12 * beta[k, -1, j]) - theta)
                    ##定义三对角矩阵
                    a1 = np.array([1 / (12 * beta[k, l, j]) - theta for l in range(2, len(x) - 1 + 1)])  ###偏移量为1
                    a2 = np.array([10 / (12 * beta[k, l, j]) + 2 * theta for l in range(1, len(x) - 2 + 1)])  ###偏移量为0
                    a3 = np.array([1 / (12 * beta[k, l, j]) - theta for l in range(1, len(x) - 2 + 1)])  ###偏移量为-1
                    D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    ustarstar[k, 1:-1, j] = sparse.linalg.spsolve(D, bb)

            ######## 求解u^{i+1}
            for k in range(1, len(y) - 1):
                for j in range(1, len(x) - 1):
                    ##计算右端项b
                    bb = compact(ustarstar[:, k, j] / gamma[:, k, j])
                    bb[0] = bb[0] - res[i + 1, 0, k, j] * (1 / (12 * gamma[0, k, j]) - theta)
                    bb[-1] = bb[-1] - res[i + 1, -1, k, j] * (1 / (12 * gamma[-1, k, j]) - theta)
                    ##定义三对角矩阵
                    a1 = np.array([1 / (12 * gamma[l, k, j]) - theta for l in range(2, len(z) - 1 + 1)])  ###偏移量为1
                    a2 = np.array([10 / (12 * gamma[l, k, j]) + 2 * theta for l in range(1, len(z) - 2 + 1)])  ###偏移量为0
                    a3 = np.array([1 / (12 * gamma[l, k, j]) - theta for l in range(1, len(z) - 2 + 1)])  ###偏移量为-1
                    D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(z) - 2, len(z) - 2))
                    D = sparse.csc_matrix(D)
                    ##求解三对角系统
                    res[i + 1, 1:-1, k, j] = sparse.linalg.spsolve(D, bb)
    return res

def Richardson(Nh,Mt,theta):
    res1=wave3D(Nh,Mt,theta)
    res2=wave3D(Nh,2*Mt,theta)[0::2]
    return 4/3*res2-1/3*res1

## 定义Richardson外推法，2次外推,消去h^3项
def Richardson2(Nh,Mt,theta):
    res1=Richardson(Nh,Mt,theta)
    res2=Richardson(Nh,2*Mt,theta)[0::2]
    return 8/7*res2-1/7*res1

if __name__=="__main__":
    ###定义网格
    list=[]
    # a=[12,14,16,18,20]
    a=[6,8,10,12,14]

    theta =3/4 ##权重

    # for N in a:
    for M in a:
        N =30
        h = pi / N  ###为了简单方便 两个轴的空间步长设置一样
        x = np.arange(0, pi + 1e-15, h)  ##坐标范围
        y = np.arange(0, pi + 1e-15, h)  ##坐标范围
        z = np.arange(0, pi + 1e-15, h)  ##坐标范围
        Y, Z, X = np.meshgrid(y, z, x)  ###定义网格，三维情况顺序居然有问题,不清楚怎么回事
        # M = 100
        tau = 1 / M  ###时间步长
        t = np.arange(0, 1 + 1e-15, tau)  ##坐标范围


        # ##求解方程,不外推
        # res = wave3D(N, M,theta)
        # cc = res[-1]
        # dd = np.cos(1) * np.cos(X) * np.cos(Y) * np.cos(Z)
        # aa = np.max(abs(cc - dd))
        # scientific_notation = "{:.5e}".format(aa)
        # print(scientific_notation)
        # list.append(float(scientific_notation))


        ##求解方程,外推2次
        res = Richardson2(N, M, theta)
        cc = res[-1]
        dd = np.cos(1) * np.cos(X) * np.cos(Y) * np.cos(Z)
        aa = np.max(abs(cc - dd))
        scientific_notation = "{:.5e}".format(aa)
        print(scientific_notation)
        list.append(float(scientific_notation))


    print('收敛阶')
    b=list
    c=[]
    for i in  range(len(a)-1):
        c.append(np.log(b[i]/b[i+1])/np.log(a[i+1]/a[i]))
    for i in c:
        scientific_notation = "{:.4f}".format(i)
        print(scientific_notation)


