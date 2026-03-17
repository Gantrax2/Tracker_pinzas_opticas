import numpy as np
import matplotlib.pyplot as plt

lista=np.loadtxt('hi.txt',delimiter=',')


'''
t=np.linspace(0,10,10)
y=2*t**2-4*t+3
t2=np.linspace(11,25,15)
y2=2*t2**2-4*t2+3

a=open('hi.txt', 'w')
st1=''
for i in range(len(t)):
	a.write('%.2f,%.2f\n'%(t[i],y[i]))
	st1+='%.2f,%.2f\n'%(t[i],y[i])
a.close()

print('a:',open('hi.txt', 'r').read())


def appendplot(file, x,y,rounder):
	b=open(file,'r').read()
	listb=b.split('\n')[:-1]

	listc=[]
	for elem in listb:
		listc.append([])
		prev=elem.split(',')
		for eli in prev:
			listc[-1].append(float(eli))

	prelen0=len(listc)
	prelen1=len(listc[0])
	for i in range(len(x)):
		if i<prelen0:
			listc[i].append(round(x[i],rounder))
			listc[i].append(round(y[i],rounder))
		else:
			listc.append([])
			for n in range(prelen1):
				listc[i].append(0)

			listc[i].append(round(x[i],rounder))
			listc[i].append(round(y[i],rounder))

	open(file,'w').close()

	b=open(file,'w')
	for fila in range(len(listc)):
		for col in range(len(listc[fila])):
			if col!=0:
				b.write(',')
			b.write('%f'%round(listc[fila][col],rounder))
			if col == len(listc[fila])-1:
				b.write('\n')
	b.close()

appendplot('hi.txt',t2,y2,2)
print('a:',open('hi.txt', 'r').read())
'''
