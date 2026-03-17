import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit


def lineal(x,a,b):
    return a+x*b

#ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\mov_browneano_agua_45um\\01_muestra"
ruta2="_0.avi"
files=['0']#,'E','C']#,'B']
dens=['0%']#,'10%','30%']#,'40%']
listcant=[20,0,0]
r2Tarr={}
times={}
colors=['r','b','g','y','c','m']

xdens,ydens,errydens= np.loadtxt('result_tracker_completo_neff.txt', delimiter=',', skiprows=1, unpack=True)
#xdens=np.array(list(xdens[:2])+list(xdens[3:]))
#ydens=np.array(list(ydens[:2])+list(ydens[3:]))
#errydens=np.array(list(errydens[:2])+list(errydens[3:]))

popt, pcov=curve_fit(lineal, np.array(list(xdens[:2])+list(xdens[3:])), np.array(list(ydens[:2])+list(ydens[3:])))
perr=np.sqrt(np.diag(pcov))
print('offset', popt[0], '+-', perr[0], 'pendiente', popt[1], '+-', perr[1])
xteo=np.linspace(0,40,100)
yteo=lineal(xteo,popt[0],popt[1])

print(xdens, ydens, errydens)
converpxtom=0.000000094339622
                
plt.figure(figsize=(10,6))
plt.plot(xteo,yteo,'-b',label='Ajuste')
plt.errorbar(xdens,ydens,yerr=errydens,fmt='or',ms=2)
plt.xlabel('Densidad % gl')
plt.ylabel('$\eta_{eff}$')
plt.grid()
plt.legend()
plt.savefig('graf_eta.png')
plt.show()

