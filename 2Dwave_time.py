import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from scipy import sparse
import scipy as sp

pi=np.pi
## u_{i-1}-2u_{i}+u_{i+1}，即delta2(x)
def delta2(x):
    a=np.array(x)
    return a[0:-2]-2*a[1:-1]+a[2:]
## (u_{i-1}+10u_{i}+u_{i+1})/12,即1+delta2(x)/12
def compact(x):
    a=np.array(x)
    return (a[0:-2]+10*a[1:-1]+a[2:])/12
def xxleft(x,h):
    a_1=4*x[:,0]-6*x[:,1]+4*x[:,2]-x[:,3]
    a_2=4*a_1-6*x[:,0]+4*x[:,1]-x[:,2]
    aa=(-a_2+16*a_1-30*x[:,0]+16*x[:,1]-x[:,2])/(12*h**2)
    return aa
def xxright(x,h):
    aN1=4*x[:,-1]-6*x[:,-2]+4*x[:,-3]-x[:,-4]
    aN2=4*aN1-6*x[:,-1]+4*x[:,-2]-x[:,-3]
    aa=(-aN2+16*aN1-30*x[:,-1]+16*x[:,-2]-x[:,-3])/(12*h**2)
    return aa

##封装成函数
def wave(Nh,Mt,theta1):
    N=Nh
    h=pi/N    ###为了简单方便 两个轴的空间步长设置一样
    x=np.arange(0,pi+1e-15,h)  ##坐标范围
    y=np.arange(0,pi+1e-15,h)  ##坐标范围
    X, Y = np.meshgrid(x, y)  ###定义网格
    M=Mt
    tau=1/M ###时间步长
    t=np.arange(0,1+1e-15,tau)##坐标范围
    ### 解的三维数组
    res=np.zeros((len(t),len(y),len(x)))
    rho=np.zeros((len(y),len(x)))   ##ρ矩阵

    #########################自定义部分################################
    theta=theta1 ##权重θ

    ##定义a，b
    def a(x,y,t):
        return (2+np.sin(pi*t)+((np.cos(x))**2+(np.sin(y))**2)*np.exp(-t))/2
    def b(x,y,t):
        return (2+np.cos(pi*t)+t**2)/np.sqrt(x**2+y**2+1)

    ## 定义α和β
    alpha=np.zeros((len(t),len(y),len(x)))
    beta=np.zeros((len(t),len(y),len(x)))
    for i,tt in enumerate(t):
        alpha[i,:,:]=a(X,Y,tt)*tau**2/(h**2)
        beta[i,:,:]=b(X,Y,tt)*tau**2/(h**2)

    ##初始位移g
    def g(x,y):
        return 1/2*np.sin(x+pi/4)*np.cos(y)

    ##初始速度g_:
    def g_(x, y):
        return -np.sqrt(3)/2*np.sin(x+pi/4)*np.cos(y)

    ##g1=u(0,y,t)
    def g1(y, t):
        return np.sqrt(2)/2*np.cos(t+pi/3)*np.cos(y)
    ##g1yy=uyy(0,y,t)
    def g1yy(y,t):
        return -np.sqrt(2)/2*np.cos(t+pi/3)*np.cos(y)

    ##g2=u(pi,y,t)
    def g2(y, t):
        return -np.sqrt(2)/2*np.cos(t+pi/3)*np.cos(y)
    ##g2yy=uyy(pi,y,t)
    def g2yy(y,t):
        return np.sqrt(2)/2*np.cos(t+pi/3)*np.cos(y)

    ##g3=u(x,0,t)
    def g3(x, t):
        return np.cos(t+pi/3)*np.sin(x+pi/4)
    ##g3tt=utt(x,0,t)
    def g3tt(x,t):
        return -np.cos(t+pi/3)*np.sin(x+pi/4)
    ##g3xx=uxx(x,0,t)
    def g3xx(x, t):
        return -np.cos(t+pi/3)*np.sin(x+pi/4)

    ##g4=u(x,pi,t)
    def g4(x, t):
        return -np.cos(t+pi/3)*np.sin(x+pi/4)
    ##g4tt=utt(x,pi,t)
    def g4tt(x,t):
        return np.cos(t+pi/3)*np.sin(x+pi/4)
    ##g4xx=uxx(x,pi,t)
    def g4xx(x, t):
        return np.cos(t+pi/3)*np.sin(x+pi/4)

    ##定义utt
    def utt(x,y,t):
        return -np.cos(t+pi/3)*np.sin(x+pi/4)*np.cos(y)

    ##定义uxx
    def uxx(x, y, t):
        return -np.cos(t+pi/3)*np.sin(x+pi/4)*np.cos(y)

    ##定义uyy
    def uyy(x, y, t):
        return -np.cos(t+pi/3)*np.sin(x+pi/4)*np.cos(y)

    ##源项函数s
    def ss(x,y,t):
        return utt(x,y,t)-a(x,y,t)*uxx(x,y,t)-b(x,y,t)*uyy(x,y,t)

    ## 定义源项s
    s=np.zeros((len(t),len(y),len(x)))
    for i,tt in enumerate(t):
        s[i,:,:]=ss(X,Y,tt)

    '''没有封装进去，不太好封装，自己算出来'''
    ##源项函数在0时刻对t的导数
    def ss_t(x,y):
        res=np.sin(pi/3)*np.sin(x+pi/4)*np.cos(y)\
        -a(x,y,0)*np.sin(pi/3)*np.sin(x+pi/4)*np.cos(y)-uyy(x,y,0)*(2+pi*np.cos(pi*0)-((np.cos(x))**2+(np.sin(y))**2)*np.exp(-0))/2   \
        -b(x,y,0)*np.sin(pi/3)*np.sin(x+pi/4)*np.cos(y)-uyy(x,y,0)*0/np.sqrt(x**2+y**2+1)
        return res

    '''没有封装进去，不太好封装，自己算出来'''
    rho=a(X,Y,0)*np.sqrt(3)/2*np.sin(X+pi/4)*np.cos(Y)\
        -1/2*np.sin(X+pi/4)*np.cos(Y)*(2+pi*np.cos(pi*0)-((np.cos(x))**2+(np.sin(y))**2)*np.exp(-0))/2 \
        +b(X,Y,0)*np.sqrt(3)/2*np.sin(X+pi/4)*np.cos(Y)\
        -1/2*np.sin(X+pi/4)*np.cos(Y)*0/np.sqrt(X**2+Y**2+1)+ss_t(X,Y)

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
    ubar[:,0]=res[1,:,0]-1/2*h**2*beta[1,:,0]*g1yy(y,tau)
    #x上边界
    ubar[:,-1]=res[1,:,-1]-1/2*h**2*beta[1,:,-1]*g2yy(y,tau)


    f = res[0]+tau*g_(X,Y)-tau**3*rho/3+tau**2*s[1]/2 ##右端简记为f
    ######## 对y=0,1,2,...求解ubar
    for k in range(len(y)):
        ##计算右端项b
        bb=compact(f[k,:]/alpha[1,k,:])
        bb[0]=bb[0]-ubar[k,0]*(1/(12*alpha[1,k,0])-1/2)
        bb[-1]=bb[-1]-ubar[k,-1]*(1/(12*alpha[1,k,-1])-1/2)
        ##定义三对角矩阵
        a1 = np.array([1/(12*alpha[1,k,l])-1/2 for l in range(2,len(x)-1+1)])  ###偏移量为1
        a2 = np.array([10/(12*alpha[1,k,l])+1 for l in range(1,len(x)-2+1)]) ###偏移量为0
        a3 = np.array([1/(12*alpha[1,k,l])-1/2 for l in range(1, len(x)-2+1)])  ###偏移量为-1
        D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
        D = sparse.csc_matrix(D)
        ##求解三对角系统
        ubar[k,1:-1]=sparse.linalg.spsolve(D,bb)

    ########## 对x=0,1,2,...求解u^{1}
    for k in range(1,len(x)-1):
        ##计算右端项bb
        bb = compact(ubar[:,k]/beta[1,:,k])
        bb[0] = bb[0]-res[1,0,k]*(1/(12*beta[1,0,k])-1/2)
        bb[-1] = bb[-1]-res[1,-1,k]*(1/(12*beta[1,-1,k])-1/2)
        ##定义三对角矩阵
        a1 = np.array([1 / (12 * beta[1,l, k]) - 1/2 for l in range(2, len(x) - 1 + 1)])  ###偏移量为1
        a2 = np.array([10 / (12 * beta[1,l, k]) + 1 for l in range(1, len(x) - 2 + 1)])  ###偏移量为0
        a3 = np.array([1 / (12 * beta[1,l, k]) - 1/2 for l in range(1, len(x) - 2 + 1)])  ###偏移量为-1
        D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
        D = sparse.csc_matrix(D)
        ##求解三对角系统
        res[1,1:-1,k] = sparse.linalg.spsolve(D, bb)


    ##初始化uwanBeta和uwanwanBeta,ustar
    uwBeta=np.zeros((len(y),len(x)))
    uwwBeta=np.zeros((len(y),len(x)))
    ustar=np.zeros((len(y),len(x)))
    uwstar_a=np.zeros((len(y),len(x)))
    uwwstar_a = np.zeros((len(y), len(x)))

    # i=1#时间
    # tt=tau##时间点,循环求解的时候只求到倒数第二层
    for i,tt in enumerate(t):
        if 1<= i <len(t)-1 :
            ##计算uw的边界
            #y下边界
            uwBeta[0,:]=(res[i,0,:]+(1-2*theta)/2*h**2*beta[i,0,:]
                        *(g3tt(x,tt)-a(x,0,tt)*g3xx(x,tt)-s[i,0,:])/b(x,0,tt))/beta[i,0,:]
            #y上边界
            uwBeta[-1,:]=(res[i,-1,:]+(1-2*theta)/2*h**2*beta[i,-1,:]
                        *(g4tt(x,tt)-a(x,pi,tt)*g4xx(x,tt)-s[i,-1,:])/b(x,pi,tt))/beta[i,-1,:]

            ########## 对x=0,1,2,...求解uwanBeta
            for k in range(len(x)):
                ##计算右端项bb
                bb = compact(res[i,:,k]/beta[i,:,k])+(1-2*theta)/2*delta2(res[i,:,k])
                bb[0] = bb[0]-uwBeta[0,k]/12
                bb[-1] = bb[-1]-uwBeta[-1,k]/12
                ##定义三对角矩阵
                a1=(1/12)*np.ones(len(x)-3)     ###偏移量为1
                a2=(10/12)*np.ones(len(x)-2)      ###偏移量为0
                D=sparse.diags([a1,a2,a1],[1,0,-1],shape=(len(x)-2,len(x)-2))
                D=sparse.csc_matrix(D)
                ##求解三对角系统
                uwBeta[1:-1,k] = sparse.linalg.spsolve(D, bb)

            uw=uwBeta*beta[i]

            ##计算uwanstaralpha的边界，用了单侧4阶逼近
            ##x下边界
            uwstar_a[:,0]=(uw[:,0]+(1-2*theta)/2*h**2*alpha[i,:,0]*xxleft(uw,h))/alpha[i,:,0]      ##x=0
            ##x上边界
            uwstar_a[:,-1]=(uw[:,-1]+(1-2*theta)/2*h**2*alpha[i,:,-1]*xxright(uw,h))/alpha[i,:,-1] ##x=pi

            ######## 对y=0,1,2,...求解uwstar_a
            ##定义三对角矩阵
            a1=(1/12)*np.ones(len(x)-3)     ###偏移量为1
            a2=(10/12)*np.ones(len(x)-2)      ###偏移量为0
            D=sparse.diags([a1,a2,a1],[1,0,-1],shape=(len(x)-2,len(x)-2))
            D=sparse.csc_matrix(D)
            for k in range(len(y)):
                ##计算右端项b
                bb=compact(uw[k,:]/alpha[i,k,:])+(1-2*theta)/2*delta2(uw[k,:])
                bb[0]=bb[0]-uwstar_a[k,0]/12
                bb[-1]=bb[-1]-uwstar_a[k,-1]/12
                ##求解三对角系统
                uwstar_a[k,1:-1]=sparse.linalg.spsolve(D,bb)

            uwstar=uwstar_a*alpha[i]



            ##计算uww的边界
            # y下边界
            uwwBeta[0, :] = (res[i-1, 0, :]-theta* h ** 2 * beta[i-1,0, :]
                            *(g3tt(x,tt-tau)-a(x, 0,tt-tau)*g3xx(x,tt-tau)-s[i-1,0,:])/b(x, 0,tt-tau))/beta[i-1,0, :]
            # y上边界
            uwwBeta[-1, :] = (res[i-1, -1, :] -theta* h ** 2 * beta[i-1,-1, :]
                            *(g4tt(x,tt-tau)-a(x, pi,tt-tau)*g4xx(x,tt-tau)-s[i-1, -1, :]) / b(x, pi,tt-tau)) / beta[i-1,-1, :]

            ########## 对x=0,1,2,...求解uwanwanBeta
            for k in range(len(x)):
                ##计算右端项bb
                bb = compact(res[i-1, :, k] / beta[i-1,:, k]) - theta * delta2(res[i-1, :, k])
                bb[0] = bb[0] - uwwBeta[0, k] / 12
                bb[-1] = bb[-1] - uwwBeta[-1, k] / 12
                ##定义三对角矩阵
                a1 = (1 / 12) * np.ones(len(x) - 3)  ###偏移量为1
                a2 = (10 / 12) * np.ones(len(x) - 2)  ###偏移量为0
                D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                D = sparse.csc_matrix(D)
                ##求解三对角系统
                uwwBeta[1:-1, k] = sparse.linalg.spsolve(D, bb)

            uww = uwwBeta * beta[i-1]

            ##计算uwanwanstaralpha的边界，用了单侧4阶逼近
            ##x下边界
            uwwstar_a[:, 0] = (uww[:, 0] -theta * h ** 2 * alpha[i-1, :, 0] * xxleft(uww, h)) / alpha[i-1, :,0]  ##x=0
            ##x上边界
            uwwstar_a[:, -1] = (uww[:, -1] -theta * h ** 2 * alpha[i-1, :, -1] * xxright(uww, h)) / alpha[i-1,:,-1]  ##x=pi

            ######## 对y=0,1,2,...求解uwwstar_a
            ##定义三对角矩阵
            a1 = (1 / 12) * np.ones(len(x) - 3)  ###偏移量为1
            a2 = (10 / 12) * np.ones(len(x) - 2)  ###偏移量为0
            D = sparse.diags([a1, a2, a1], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
            D = sparse.csc_matrix(D)
            for k in range(len(y)):
                ##计算右端项b
                bb = compact(uww[k, :] / alpha[i-1, k, :]) -theta * delta2(uww[k, :])
                bb[0] = bb[0] - uwwstar_a[k, 0] / 12
                bb[-1] = bb[-1] - uwwstar_a[k, -1] / 12
                ##求解三对角系统
                uwwstar_a[k, 1:-1] = sparse.linalg.spsolve(D, bb)

            uwwstar = uwwstar_a * alpha[i-1]



            ##计算ustar的边界
            #x下边界
            ustar[:,0]=res[i+1,:,0]-theta*h**2*beta[i+1,:,0]*g1yy(y,tt+tau)
            #x上边界
            ustar[:,-1]=res[i+1,:,-1]-theta*h**2*beta[i+1,:,-1]*g2yy(y,tt+tau)


            ######## 对y=0,1,2,...求解ustar
            for k in range(len(y)):
                ##计算右端项b
                bb=compact((2*uwstar[k,:]-uwwstar[k,:])/alpha[i+1,k,:])\
                   +compact(tau**2*(theta*s[i+1,k,:]+(1-2*theta)*s[i,k,:]+theta*s[i-1,k,:])/alpha[i+1,k,:])
                bb[0]=bb[0]-ustar[k,0]*(1/(12*alpha[i+1,k,0])-theta)
                bb[-1]=bb[-1]-ustar[k,-1]*(1/(12*alpha[i+1,k,-1])-theta)
                ##定义三对角矩阵
                a1 = np.array([1/(12*alpha[i+1,k,l])-theta for l in range(2,len(x)-1+1)])  ###偏移量为1
                a2 = np.array([10/(12*alpha[i+1,k,l])+2*theta for l in range(1,len(x)-2+1)]) ###偏移量为0
                a3 = np.array([1/(12*alpha[i+1,k,l])-theta for l in range(1, len(x)-2+1)])  ###偏移量为-1
                D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                D = sparse.csc_matrix(D)
                ##求解三对角系统
                ustar[k,1:-1]=sparse.linalg.spsolve(D,bb)

            ######## 对x=0,1,2,...求解u^{i+1}
            for k in range(1,len(x)-1):
                ##计算右端项b
                bb=compact(ustar[:,k]/beta[i+1,:,k])
                bb[0]=bb[0]-res[i+1,0,k]*(1/(12*beta[i+1,0,k])-theta)
                bb[-1]=bb[-1]-res[i+1,-1,k]*(1/(12*beta[i+1,-1,k])-theta)
                ##定义三对角矩阵
                a1 = np.array([1/(12*beta[i+1,l,k])-theta for l in range(2,len(x)-1+1)])  ###偏移量为1
                a2 = np.array([10/(12*beta[i+1,l,k])+2*theta for l in range(1,len(x)-2+1)]) ###偏移量为0
                a3 = np.array([1/(12*beta[i+1,l,k])-theta for l in range(1, len(x)-2+1)])  ###偏移量为-1
                D = sparse.diags([a1, a2, a3], [1, 0, -1], shape=(len(x) - 2, len(x) - 2))
                D = sparse.csc_matrix(D)
                ##求解三对角系统
                res[i+1,1:-1,k]=sparse.linalg.spsolve(D,bb)
    return res

## 定义Richardson外推法
def Richardson(Nh,Mt,theta):
    res1=wave(Nh,Mt,theta)
    res2=wave(Nh,2*Mt,theta)[0::2]
    return 4/3*res2-1/3*res1

## 定义Richardson外推法，2次外推,消去h^3项
def Richardson2(Nh,Mt,theta):
    res1=Richardson(Nh,Mt,theta)
    res2=Richardson(Nh,2*Mt,theta)[0::2]
    return 8/7*res2-1/7*res1


if __name__=="__main__":
    ###定义网格
    list=[]
    # a=[10,11,12,13,14]
    a = [10,15,20,25,30]

    theta=3/4 ###定义权重

    # for N in a:
    for M in a:
        N=100
        h=pi/N    ###为了简单方便 两个轴的空间步长设置一样
        x=np.arange(0,pi+1e-15,h)  ##坐标范围
        y=np.arange(0,pi+1e-15,h)  ##坐标范围
        X, Y = np.meshgrid(x, y)  ###定义网格
        # M=100
        tau=1/M ###时间步长
        t=np.arange(0,1+1e-15,tau)##坐标范围

        #求解方程,不外推
        res = wave(N, M,theta)
        cc = res[-1]
        dd = np.cos(1+pi/3)*np.sin(X+pi/4)*np.cos(Y)
        aa = np.max(abs(cc - dd))
        scientific_notation = "{:.5e}".format(aa)
        print(scientific_notation)
        list.append(float(scientific_notation))

        # ##求解方程，外推2次
        # res=Richardson2(N,M,theta)
        # cc=res[-1]
        # dd=np.cos(1+pi/3)*np.sin(X+pi/4)*np.cos(Y)
        # aa=np.max(abs(cc-dd))
        # scientific_notation = "{:.5e}".format(aa)
        # print(scientific_notation)
        # list.append(float(scientific_notation))



    print('收敛阶')
    b=list
    c=[]
    for i in  range(len(a)-1):
        c.append(np.log(b[i]/b[i+1])/np.log(a[i+1]/a[i]))
    for i in c:
        scientific_notation = "{:.4f}".format(i)
        print(scientific_notation)

