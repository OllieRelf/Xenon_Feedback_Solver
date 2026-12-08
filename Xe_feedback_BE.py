import numpy as np
import scipy as scp
import matplotlib.pyplot as plt

def be_step(y, dt, rho_next, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, phi_next):
    lam_C = lam_I
    
    M_next = np.array([[(rho_next - beta)/mean_life, lam_C, 0.0, 0.0],
                       [beta / mean_life, -lam_C, 0.0, 0.0],
                       [gamma_I*sig_f, 0.0, -lam_I, 0.0],
                       [gamma_Xe*sig_f, 0.0, lam_I, -lam_Xe - sig_a_Xe*phi_next]])
    I = np.eye(4)
    A = I - dt * M_next
    y_next = np.linalg.solve(A, y)
    return y_next


def be_step_iterable(y, dt, rho_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu):
    phi_next = y[0]
    rho_next = rho_ext - (sig_a_Xe * y[3]) / (nu * sig_f)
    return be_step(y, dt, rho_next, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, phi_next)


def Xe_solver(init, dt, rho_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, num_steps):
    guess = np.array(init)
    output = np.empty((num_steps + 1, len(init)))
    output[0] = init
    for i in range(1, num_steps+1):
        guess = be_step_iterable(guess, dt, rho_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu)
        output[i] = guess
    return output


def prke_xe_reference(y0, rho_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, t_eval):
    lam_C = lam_I

    def rhs(t, y):
        n, C, I, X = y
        rho = rho_ext - (sig_a_Xe * X) / (nu * sig_f)
        
        dn_dt = ((rho - beta) / mean_life) * n + lam_C * C
        dC_dt = (beta / mean_life) * n - lam_C * C
        dI_dt = gamma_I * sig_f * n - lam_I * I
        dX_dt = gamma_Xe * sig_f * n + lam_I * I - (lam_Xe + sig_a_Xe * n) * X
        
        return [dn_dt, dC_dt, dI_dt, dX_dt]

    def jac(t, y):
        n, C, I, X = y
        rho = rho_ext - (sig_a_Xe*X)/(nu*sig_f)
        return np.array([[(rho - beta)/mean_life, lam_C, 0.0, -(sig_a_Xe*n) / (nu*sig_f*mean_life)],
            [beta / mean_life, -lam_C, 0.0, 0.0],
            [gamma_I*sig_f, 0.0, -lam_I, 0.0],
            [gamma_Xe*sig_f - sig_a_Xe*X, 0.0, lam_I, -lam_Xe - sig_a_Xe*n]])
    sol = scp.integrate.solve_ivp(fun=rhs, t_span=(0.0, t_eval[-1]), y0=y0, method='Radau', t_eval=t_eval, jac=jac, rtol=1e-12, atol=1e-14)
    return sol.y.T



#Verification Tests
#Variable initiation
time_length = 100
steps = [5000, 10000, 50000, 100000, 500000]
error = []
n0 = 1e13
rho = 0.005
beta = 0.0065
mean_life = 1e-4
lam_I = 2.93e-5
lam_Xe = 2.1e-5
gamma_I = 0.063
gamma_Xe = 0.065
sig_f = 0.08
sig_a_Xe = 2.6e-18
nu = 2.7
#Steady state calculations
C0 = beta/(lam_I*mean_life)*n0
I0 = gamma_I * sig_f * n0 / lam_I
X0 = (gamma_Xe*sig_f*n0 + lam_I*I0)/(lam_Xe + sig_a_Xe*n0)
y0 = [n0, C0, I0, X0]
rho_xe_0 = (sig_a_Xe*X0)/(nu*sig_f)
rho_total_ext = rho + rho_xe_0
#Time step loop
for i in steps:
    stepsize = time_length/i
    time = np.linspace(0, stepsize*i, i+1)
    benchmark = prke_xe_reference(y0, rho_total_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, time)[:, 0]
    numerical = Xe_solver(y0, stepsize, rho_total_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, i)[:, 0]
    err = np.max(np.abs(numerical - benchmark))
    error.append(err)
plt.loglog(steps, error)
plt.grid(True)
plt.show()


#Shutdown time iteration
steps = 50000
shutdown_times = [2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40]
for period in shutdown_times:
    time_length = period*3600
    n0 = 1e13
    rho = -0.0325
    beta = 0.0065
    mean_life = 1e-4
    lam_I = 2.93e-5
    lam_Xe = 2.1e-5
    gamma_I = 0.063
    gamma_Xe = 0.065
    sig_f = 0.08
    sig_a_Xe = 2.6e-18
    nu = 2.7
    C0 = beta / (lam_I * mean_life) * n0
    I0 = gamma_I * sig_f * n0 / lam_I
    X0 = (gamma_Xe * sig_f * n0 + lam_I * I0) / (lam_Xe + sig_a_Xe * n0)
    y0 = [n0, C0, I0, X0]
    rho_xe_0 = (sig_a_Xe * X0) / (nu * sig_f)
    rho_total_ext = rho + rho_xe_0
    stepsize = time_length/steps
    Xe_feedback_solution = Xe_solver(y0, stepsize, rho_total_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, steps)

    time_length = 10*3600
    n0 = Xe_feedback_solution[steps-1, 0]
    rho = 0.005
    beta = 0.0065
    mean_life = 1e-4
    lam_I = 2.93e-5
    lam_Xe = 2.1e-5
    gamma_I = 0.063
    gamma_Xe = 0.065
    sig_f = 0.08
    sig_a_Xe = 2.6e-18
    nu = 2.7
    C0 = Xe_feedback_solution[steps-1, 1]
    I0 = Xe_feedback_solution[steps-1, 2]
    X0 = Xe_feedback_solution[steps-1, 3]
    y0 = [n0, C0, I0, X0]
    rho_xe_0 = (sig_a_Xe * X0) / (nu * sig_f)
    rho_total_ext = rho + rho_xe_0
    stepsize = time_length/steps
    Xe_feedback_solution = Xe_solver(y0, stepsize, rho_total_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, steps)
    solu = Xe_feedback_solution[:, 0]
    time = np.linspace(stepsize, stepsize*steps, len(solu))
    plt.plot(time, solu, label = f'{period} hours')
plt.legend()
plt.show()


#Scram into startup power history
steps = 50000
scram_history = []
time_length1 = 30*3600
n0 = 1e13
rho = -0.0325
beta = 0.0065
mean_life = 1e-4
lam_I = 2.93e-5
lam_Xe = 2.1e-5
gamma_I = 0.063
gamma_Xe = 0.065
sig_f = 0.08
sig_a_Xe = 2.6e-18
nu = 2.7
C0 = beta / (lam_I * mean_life) * n0
I0 = gamma_I * sig_f * n0 / lam_I
X0 = (gamma_Xe * sig_f * n0 + lam_I * I0) / (lam_Xe + sig_a_Xe * n0)
y0 = [n0, C0, I0, X0]
rho_xe_0 = (sig_a_Xe * X0) / (nu * sig_f)
rho_total_ext = rho + rho_xe_0
stepsize = time_length1/steps
Xe_feedback_solution = Xe_solver(y0, stepsize, rho_total_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, steps)
scram_history = Xe_feedback_solution[:, 0]

time_length2 = 10*3600
n0 = Xe_feedback_solution[steps-1, 0]
rho = 0.005
beta = 0.0065
mean_life = 1e-4
lam_I = 2.93e-5
lam_Xe = 2.1e-5
gamma_I = 0.063
gamma_Xe = 0.065
sig_f = 0.08
sig_a_Xe = 2.6e-18
nu = 2.7
C0 = Xe_feedback_solution[steps-1, 1]
I0 = Xe_feedback_solution[steps-1, 2]
X0 = Xe_feedback_solution[steps-1, 3]
y0 = [n0, C0, I0, X0]
rho_xe_0 = (sig_a_Xe * X0) / (nu * sig_f)
rho_total_ext = rho + rho_xe_0
stepsize = time_length2/steps
Xe_feedback_solution = Xe_solver(y0, stepsize, rho_total_ext, beta, mean_life, lam_I, lam_Xe, gamma_I, gamma_Xe, sig_f, sig_a_Xe, nu, steps)
solu = Xe_feedback_solution[:, 0]
power_history = np.concatenate((scram_history, solu))
time = np.linspace(stepsize, time_length1+time_length2, steps*2+2)
plt.plot(time, power_history)
plt.show()