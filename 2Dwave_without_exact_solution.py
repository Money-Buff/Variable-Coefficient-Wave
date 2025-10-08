import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import sparse
import scipy as sp
import time

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['text.usetex'] = True  # 启用 LaTeX

pi=np.pi
## u_{i-1}-2u_{i}+u_{i+1}，即delta2(x)
def delta2(x):
    a=np.array(x)
    return a[0:-2]-2*a[1:-1]+a[2:]
## (u_{i-1}+10u_{i}+u_{i+1})/12,即1+delta2(x)/12
def compact(x):
    a=np.array(x)
    return (a[0:-2]+10*a[1:-1]+a[2:])/12

####  无真解模拟

##封装成函数
def wave(N,M,T,theta):
    h=28/N    ###为了简单方便 两个轴的空间步长设置一样
    x=np.arange(-14,14+1e-10,h)  ## x ∈ [-14,14] 坐标范围
    y=np.arange(-14,14+1e-10,h)  ## y ∈ [-14,14] 坐标范围
    X, Y = np.meshgrid(x, y)  ###定义网格

    tau=T/M ###时间步长
    t=np.arange(0,T+1e-10,tau)## t ∈ [0,T]
    ### 解的三维数组
    res=np.zeros((len(t),len(y),len(x)))
    list=[]
    #########################自定义部分################################
    ##定义a，b
    def a(x,y):
        return np.where((-14 <= x) & (x <= 0), 1, 0.5)

    def b(x,y):
        return np.where((-14 <= y) & (y <= 0), 1.5, 1)

    ## 定义α和β
    alpha=a(X,Y)*tau**2/(h**2)
    beta=b(X,Y)*tau**2/(h**2)

    ##初始位移g
    def g(x,y):
        return 4*np.arctan(np.exp(3-np.sqrt(x**2+y**2)))

    ##初始速度g_:
    def g_(x, y):
        return x*0

    ##g1=u(-14,y,t)
    def g1(y, t):
        return y*0
    ##g1yy=uyy(-14,y,t)
    def g1yy(y,t):
        return y*0

    ##g2=u(14,y,t)
    def g2(y, t):
        return y*0
    ##g2yy=uyy(14,y,t)
    def g2yy(y,t):
        return y*0

    ##g3=u(x,-14,t)
    def g3(x, t):
        return x*0
    ##g3tt=utt(x,-14,t)
    def g3tt(x,t):
        return x*0
    ##g3xx=uxx(x,-14,t)
    def g3xx(x, t):
        return x*0

    ##g4=u(x,14,t)
    def g4(x, t):
        return x*0
    ##g4tt=utt(x,14,t)
    def g4tt(x,t):
        return x*0
    ##g4xx=uxx(x,14,t)
    def g4xx(x, t):
        return x*0

    ## 源项
    def s(u,x,y,t):
        return -np.sin(u)

    rho=X*0

    #########################自定义部分################################


    #################以下是已经封装好的算法
    ##初值条件
    u_0=g(X,Y) ##初值
    res[0,:,:]=u_0
    ##边界条件 都是狄利克雷边界
    for i,tt in enumerate(t):
        res[i,:,0]=g1(y,tt)  ##x左边界
        res[i,:,-1]=g2(y,tt)  ##x右边界
        res[i,0,:]=g3(x,tt)  ##y=0
        res[i,-1,:]=g4(x,tt)    ##y=pi


    ###计算ubar的边界
    ubar=np.zeros((len(y),len(x)))
    #x下边界
    ubar[:,0]=res[1,:,0]-1/2*h**2*beta[:,0]*g1yy(y,tau)
    #x上边界
    ubar[:,-1]=res[1,:,-1]-1/2*h**2*beta[:,-1]*g2yy(y,tau)

    u_1=res[0]
    f = res[0]+tau*g_(X,Y)-tau**3*rho/3+tau**2*s(u_1,X,Y,tau)/2 ##右端简记为f
    ######## 对y=0,1,2,...求解ubar
    for k in range(len(y)):
        ##计算右端项b
        bb=compact(f[k,:]/alpha[k,:])
        bb[0]=bb[0]-ubar[k,0]*(1/(12*alpha[k,0])-1/2)
        bb[-1]=bb[-1]-ubar[k,-1]*(1/(12*alpha[k,-1])-1/2)
        ##定义三对角矩阵
        a1 = np.array([1/(12*alpha[k,l])-1/2 for l in range(2,len(x)-1+1)])  ###偏移量为1
        a2 = np.array([10/(12*alpha[k,l])+1 for l in range(1,len(x)-2+1)]) ###偏移量为0
        a3 = np.array([1/(12*alpha[k,l])-1/2 for l in range(1, len(x)-2+1)])  ###偏移量为-1
        D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
        D = sparse.csc_matrix(D)
        ##求解三对角系统
        ubar[k,1:-1]=sparse.linalg.spsolve(D,bb)

    ########## 对x=0,1,2,...求解u^{1}
    for k in range(1,len(x)-1):
        ##计算右端项bb
        bb = compact(ubar[:,k]/beta[:,k])
        bb[0] = bb[0]-res[1,0,k]*(1/(12*beta[0,k])-1/2)
        bb[-1] = bb[-1]-res[1,-1,k]*(1/(12*beta[-1,k])-1/2)
        ##定义三对角矩阵
        a1 = np.array([1 / (12 * beta[l, k]) - 1/2 for l in range(2, len(x) - 1 + 1)])  ###偏移量为1
        a2 = np.array([10 / (12 * beta[l, k]) + 1 for l in range(1, len(x) - 2 + 1)])  ###偏移量为0
        a3 = np.array([1 / (12 * beta[l, k]) - 1/2 for l in range(1, len(x) - 2 + 1)])  ###偏移量为-1
        D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
        D = sparse.csc_matrix(D)
        ##求解三对角系统
        res[1,1:-1,k] = sparse.linalg.spsolve(D, bb)


    ##初始化uwanBeta和uwanwanBeta,ustar
    uwBeta=np.zeros((len(y),len(x)))
    uwwBeta=np.zeros((len(y),len(x)))
    ustar=np.zeros((len(y),len(x)))

    # i=1#时间
    # tt=tau##时间点,循环求解的时候只求到倒数第二层
    for i,tt in enumerate(t):
        if i%int((len(t)-1)/4)==0:
            list.append(res[i])
        if (i+1)%100==0:
            print('i:',i+1)
        if 1<= i <len(t)-1 :
            ##计算uw的边界
            #y下边界
            uwBeta[0,:]=(res[i,0,:]+(1-2*theta)/2*h**2*beta[0,:]
                        *(g3tt(x,tt)-a(x,0)*g3xx(x,tt)-s(res[i],X,Y,tt)[0,:])/b(x,0))/beta[0,:]
            #y上边界
            uwBeta[-1,:]=(res[i,-1,:]+(1-2*theta)/2*h**2*beta[-1,:]
                        *(g4tt(x,tt)-a(x,pi)*g4xx(x,tt)-s(res[i],X,Y,tt)[-1,:])/b(x,pi))/beta[-1,:]

            ########## 对x=0,1,2,...求解uwanBeta
            for k in range(len(x)):
                ##计算右端项bb
                bb = compact(res[i,:,k]/beta[:,k])+(1-2*theta)/2*delta2(res[i,:,k])
                bb[0] = bb[0]-uwBeta[0,k]/12
                bb[-1] = bb[-1]-uwBeta[-1,k]/12
                ##定义三对角矩阵
                a1=(1/12)*np.ones(len(x)-3)     ###偏移量为1
                a2=(10/12)*np.ones(len(x)-2)      ###偏移量为0
                D=sparse.diags([a1,a2,a1],[1,0,-1],shape=(len(x)-2,len(x)-2))
                D=sparse.csc_matrix(D)
                ##求解三对角系统
                uwBeta[1:-1,k] = sparse.linalg.spsolve(D, bb)

            uw=uwBeta*beta
            ##计算uww的边界
            # y下边界
            uwwBeta[0, :] = (res[i-1, 0, :]-theta* h ** 2 * beta[0, :]
                            *(g3tt(x,tt-tau)-a(x, 0)*g3xx(x,tt-tau)-s(res[i-1],X,Y,tt-tau)[0,:])/b(x, 0))/beta[0, :]
            # y上边界
            uwwBeta[-1, :] = (res[i-1, -1, :] -theta* h ** 2 * beta[-1, :]
                            *(g4tt(x,tt-tau)-a(x, pi)*g4xx(x,tt-tau)-s(res[i-1],X,Y,tt-tau)[ -1, :]) / b(x, pi)) / beta[-1, :]

            ########## 对x=0,1,2,...求解uwanwanBeta
            for k in range(len(x)):
                ##计算右端项bb
                bb = compact(res[i-1, :, k] / beta[:, k]) - theta * delta2(res[i-1, :, k])
                bb[0] = bb[0] - uwwBeta[0, k] / 12
                bb[-1] = bb[-1] - uwwBeta[-1, k] / 12
                ##定义三对角矩阵
                a1 = (1 / 12) * np.ones(len(x) - 3)  ###偏移量为1
                a2 = (10 / 12) * np.ones(len(x) - 2)  ###偏移量为0
                D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                D = sparse.csc_matrix(D)
                ##求解三对角系统
                uwwBeta[1:-1, k] = sparse.linalg.spsolve(D, bb)

            uww = uwwBeta * beta
            ##计算ustar的边界
            #x下边界
            ustar[:,0]=res[i+1,:,0]-theta*h**2*beta[:,0]*g1yy(y,tt+tau)
            #x上边界
            ustar[:,-1]=res[i+1,:,-1]-theta*h**2*beta[:,-1]*g2yy(y,tt+tau)


            ######## 对y=0,1,2,...求解ustar
            for k in range(len(y)):
                ##计算右端项b
                bb=2*compact(uw[k,:]/alpha[k,:])+(1-2*theta)*delta2(uw[k,:])\
                   -compact(uww[k,:]/alpha[k,:])+theta*delta2(uww[k,:])\
                   +compact(tau**2*(theta*s(2*res[i]-res[i-1],X,Y,tt+tau)[k,:]
                            +(1-2*theta)*s(res[i],X,Y,tt)[k,:]+theta*s(res[i-1],X,Y,tt-tau)[k,:])/alpha[k,:])
                bb[0]=bb[0]-ustar[k,0]*(1/(12*alpha[k,0])-theta)
                bb[-1]=bb[-1]-ustar[k,-1]*(1/(12*alpha[k,-1])-theta)
                ##定义三对角矩阵
                a1 = np.array([1/(12*alpha[k,l])-theta for l in range(2,len(x)-1+1)])  ###偏移量为1
                a2 = np.array([10/(12*alpha[k,l])+2*theta for l in range(1,len(x)-2+1)]) ###偏移量为0
                a3 = np.array([1/(12*alpha[k,l])-theta for l in range(1, len(x)-2+1)])  ###偏移量为-1
                D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                D = sparse.csc_matrix(D)
                ##求解三对角系统
                ustar[k,1:-1]=sparse.linalg.spsolve(D,bb)

            ######## 对x=0,1,2,...求解u^{i+1}
            for k in range(1,len(x)-1):
                ##计算右端项b
                bb=compact(ustar[:,k]/beta[:,k])
                bb[0]=bb[0]-res[i+1,0,k]*(1/(12*beta[0,k])-theta)
                bb[-1]=bb[-1]-res[i+1,-1,k]*(1/(12*beta[-1,k])-theta)
                ##定义三对角矩阵
                a1 = np.array([1/(12*beta[l,k])-theta for l in range(2,len(x)-1+1)])  ###偏移量为1
                a2 = np.array([10/(12*beta[l,k])+2*theta for l in range(1,len(x)-2+1)]) ###偏移量为0
                a3 = np.array([1/(12*beta[l,k])-theta for l in range(1, len(x)-2+1)])  ###偏移量为-1
                D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                D = sparse.csc_matrix(D)
                ##求解三对角系统
                res[i+1,1:-1,k]=sparse.linalg.spsolve(D,bb)
    return np.array(list)

## 定义Richardson外推法
def Richardson(Nh,Mt,theta):
    res1= wave(Nh, Mt, theta)
    res2= wave(Nh, 2 * Mt, theta)[0::2]
    return 4/3*res2-1/3*res1

## 定义Richardson外推法，2次外推,消去h^3项
def Richardson2(Nh,Mt,theta):
    res1=Richardson(Nh,Mt,theta)
    res2=Richardson(Nh,2*Mt,theta)[0::2]
    return 8/7*res2-1/7*res1


###定义网格
T = 16
N = 100
M = 200
h = 28 / N  ###为了简单方便 两个轴的空间步长设置一样
tau = T / M  ###时间步长
x = np.arange(-14, 14 + 1e-10, h)  ##坐标范围
y = np.arange(-14, 14 + 1e-10, h)  ##坐标范围
X, Y = np.meshgrid(x, y)  ###定义网格
t = np.arange(0, T + 1e-10, tau)  ##坐标范围
theta = 1   ###定义权重
t1=time.time()
res = wave(N, M, T, theta) ##求解方程,不外推
t2=time.time()
print("历时： ",t2-t1)
# np.save('Result.npy', res) # 文件名会自动加上 .npy 扩展名
# aa=np.load('Result.npy')

# res1=np.load('my_result1.npy')
# res=np.load('Result.npy')
for i in range(len(res)):
    Z=res[i]
    # 创建并保存 3D 表面图
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(111, projection='3d')
    surf1 = ax1.plot_surface(X, Y, Z, cmap=cm.viridis, linewidth=0, antialiased=True)
    ax1.set_title('$u$ at $t=16$')
    ax1.set_xlabel('$x$')
    ax1.set_ylabel('$y$')
    ax1.set_zlabel('$u$')
    ax1.set_xlim([-15, 15])
    ax1.set_ylim([-15, 15])
    fig1.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)
    # plt.savefig('3d_surface_16.eps', format='eps', dpi=300, bbox_inches='tight')
    plt.show() ### 必须在plt.savefig之后
    # plt.close(fig1) # 关闭图形以释放内存


# # 创建并保存等高线图
# fig2 = plt.figure()
# ax2 = fig2.add_subplot(111)
# contour2 = ax2.contourf(X, Y, Z, 20, cmap=cm.viridis)
# ax2.set_title('$u$ at $t=16$')
# ax2.set_xlabel('$x$')
# ax2.set_ylabel('$y$')
# ax2.set_xlim([-15, 15])
# ax2.set_ylim([-15, 15])
# fig2.colorbar(contour2, ax=ax2)
# plt.savefig('contour_plot_16.eps', format='eps', dpi=300, bbox_inches='tight')
# plt.show() ### 必须在plt.savefig之后
# plt.close(fig2) # 关闭图形以释放内存

