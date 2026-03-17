from scipy.optimize import curve_fit
import numpy as np



import matplotlib.pyplot as plt

# La secuencia periódica
sequence = [0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,
    0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,
    0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0,0, 7, 2, 9, 9, 2, 7, 0]
N = len(sequence)

# Realizar la Transformada Discreta de Fourier
F_k = np.fft.fft(sequence)

# Magnitudes de las frecuencias
magnitudes = np.abs(F_k)
frequencies = np.fft.fftfreq(N)

# Graficar los coeficientes de Fourier
plt.stem(frequencies, magnitudes)
plt.xlabel('Frecuencia')
plt.ylabel('Magnitud')
plt.title('Coeficientes de Fourier de la secuencia 07299270')
plt.show()


t = np.linspace(0, 10, 100000)  # Ejemplo: de 0 a 10 segundos, 1000 puntos

# Inicializar la señal continua como cero
signal = np.zeros_like(t)

# Sumar las componentes sinusoidales
for freq, ampl in zip(frequencies[:N//2], magnitudes[:N//2]):
    signal += ampl * np.sin(2 * np.pi * freq * t)
Nn=[]
An=[]
for n in range(11):
    Nn.append(n)
    An.append(sequence[n])
# Graficar la señal continua
plt.figure(figsize=(8, 6))
plt.plot(Nn, An, 'or',ms=4,label='Secuencia')
plt.plot(t, signal, label='Señal continua')
plt.xlabel('Tiempo')
plt.ylabel('Amplitud')
plt.title('Recreación de señal continua desde frecuencias y amplitudes')
plt.legend()
plt.grid(True)
plt.show()