import numpy as np
#from experiments.utils import get_exact_solution
import os
import matplotlib.pyplot as plt


methods_radical = [
    #"euler_explicite",
    "RK2",
    # "pt_milieu"
    
]




h = 0.025
T = 20
t_max = int(T/h)

#q_exact = get_exact_solution(T,h,x0)

X = [i*h for i in range(t_max)]




for method in methods_radical:
    plt.figure(figsize=(12,8))
    for sub_method in ["_precis.npz", "_init.npz"]:#,"_simulated_init.npz", "_simulated_precis.npz"]:
        data = np.load(os.path.join("solutions",method+sub_method))
        q_cipher = data["Cipher"]
        q_plain = data["Plain"]
        q_exact = data["Exact"]
        #err = np.abs(q_exact[:,0] - q_plain[:,0])
        
        err = np.abs(q_exact[:,:,None] - q_cipher).mean((1,2))
        
        plt.plot(X,err)
    err = np.abs(q_exact.flatten() - q_plain.flatten())
    plt.plot(X,err)
    plt.legend(["correction", "init","plain"])#, "simulated_init", "simulated_precis"])
    plt.title(f"Error compared to RK45 solution for {method}")
    plt.grid(True,which="both", ls="--", alpha=0.5)
    plt.ylim(1e-7, .1)
    plt.tight_layout()
    plt.yscale("log")
    plt.savefig(os.path.join("figures/error_rk45",method+".png"))

