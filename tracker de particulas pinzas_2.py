import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import os
from typing import List

import scipy.cluster.hierarchy as cluster
from scipy.spatial.distance import pdist
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from moviepy.video.io.VideoFileClip import VideoFileClip

import seaborn as sb
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gs
import pandas as pd
import scipy.stats as st

import uncertainties as u
#%%


def find_min_ancho(x,y,ancho0,deltancho, ind0=0,ymin='', ymax='', expectedpeaks=0):
    report=True
    if ymin=='':
        ymin=-9e30
    if ymax=='':
        ymax=9e30
    if expectedpeaks==0:
        ancho=ancho0
        minimos=[]
        xmin=[]
        ymin=[]
        for i in range(ind0,len(x)):
            if i >ancho and i<len(x)-ancho-1:
                if y[i]>=ymin and y[i]<=ymax:
                    NOES=False
                    for n in range(ancho*2):
                        if i-(ancho+1)+n==i:
                            pass
                        else:
                            if y[i]>y[i-(ancho+1)+n]:
                                NOES=True
                                break
                    if NOES==False:
                        minimos.append(i)
                        xmin.append(x[i])
                        ymin.append(y[i])
    else:
        for G in range(deltancho):
            ancho=ancho0+G
            minimos=[]
            xmin=[]
            ymin=[]
            for i in range(ind0,len(x)):
                if i >ancho and i<len(x)-ancho-1:
                    if y[i]>=ymin and y[i]<=ymax:
                        NOES=False
                        for n in range(ancho*2):
                            if i-(ancho+1)+n==i:
                                pass
                            else:
                                if y[i]>y[i-(ancho+1)+n]:
                                    NOES=True
                                    break
                        if NOES==False:
                            minimos.append(i)
                            xmin.append(x[i])
                            ymin.append(y[i])

            if len(minimos)==expectedpeaks:
                #print('ancho',ancho)
                break
            elif G==deltancho-1:
                print('cannot found exactly the expectedpeaks number, result breaked with %i mins founded')
                report=False
    return minimos,xmin, ymin, report

def find_max_ancho(x,y,ancho0,deltancho, ind0=0,ymin='', ymax='', expectedpeaks=0):
    report=True
    if ymin=='':
        ymin=-9e30
    if ymax=='':
        ymax=9e30
    if expectedpeaks==0:
        ancho=ancho0
        xmax=[]
        ymax=[]
        maximos=[]
        for i in range(ind0,len(x)):
            if i >ancho and i<len(x)-ancho-1:
                if y[i]>=ymin and y[i]<=ymax:
                    NOES=False
                    for n in range(ancho*2):
                        if i-(ancho+1)+n==i:
                            pass
                        else:
                            if y[i]<y[i-(ancho+1)+n]:
                                NOES=True
                                break
                    if NOES==False:
                        xmax.append(x[i])
                        ymax.append(y[i])
                        maximos.append(i)
    else:
        for G in range(deltancho):
            ancho=ancho0+G
            maximos=[]
            xmax=[]
            ymax=[]
            for i in range(ind0,len(x)):
                if i >ancho and i<len(x)-ancho-1:
                    if y[i]>=ymin and y[i]<=ymax:
                        NOES=False
                        for n in range(ancho*2):
                            if i-(ancho+1)+n==i:
                                pass
                            else:
                                if y[i]<y[i-(ancho+1)+n]:
                                    NOES=True
                                    break
                        if NOES==False:
                            maximos.append(i)
                            xmax.append(x[i])
                            ymax.append(y[i])

            if len(maximos)==expectedpeaks:
                #print('ancho',ancho)
                break
            elif G==deltancho-1:
                print('cannot found exactly the expectedpeaks number, result breaked with %i maxs founded')
                report=False
    return maximos,xmax, ymax, report

def mkdir(path, *args, **kwargs):
    try:
        os.makedirs(path, *args, **kwargs)
    except FileExistsError:
        pass

def mean(a):
    return sum(a)/len(a)
def lineal(x, a, b):
    return a*x+b

def get_first_frame(video_file):
    capture = cv.VideoCapture(video_file)
    _, frame = capture.read()
    frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    return frame


def cv_draw_text(dst, target, s):
    x, y = target
    cv.putText(dst, s, (x+1, y+1), cv.FONT_HERSHEY_PLAIN, 1.0,
               (0, 0, 0), thickness=2, lineType=cv.LINE_AA)
    cv.putText(dst, s, (x, y), cv.FONT_HERSHEY_PLAIN,
               1.0, (255, 255, 255), lineType=cv.LINE_AA)


def query_video_properties(video_file):
    capture = cv.VideoCapture(video_file)
    result = {}
    result['n_frames'] = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    result['fps'] = capture.get(cv.CAP_PROP_FPS)
    result['width'] = capture.get(cv.CAP_PROP_FRAME_WIDTH)
    result['height'] = capture.get(cv.CAP_PROP_FRAME_HEIGHT)
    return result

#click event function
def click_event(event, x, y, flags, param):
    image=globals()['image']
    waitselect=globals()['waitselect']
    selected_points=globals()['selected_points']
    selected_dist=globals()['selected_dist']
    selected_id=globals()['selected_id']
    if event == cv.EVENT_LBUTTONDOWN:
        if x>0 and x<300:
            if y>0 and y<150:
                waitselect=False
        if waitselect:

            print(x,",",y)
            selected_points.append([x,y])
            selected_dist.append(0)
            selected_id.append(-1)
            font = cv.FONT_HERSHEY_SIMPLEX
            strXY = str(x)+", "+str(y)
            cv_draw_text(image, (x+20, y+20),
                         strXY)
            cv.imshow("track_points", image)

    globals()['waitselect']=waitselect
    globals()['selected_points']=selected_points
    globals()['selected_dist']=selected_dist
    globals()['selected_id']=selected_id

def track_selected_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5):
    capture = cv.VideoCapture(video_file)
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    success, prev_frame = capture.read()
    if not success:
        print("Error al leer el primer frame del video")
        return None
    prev_frame_gray = cv.cvtColor(prev_frame, cv.COLOR_BGR2GRAY)
    prev_points = cv.goodFeaturesToTrack(
        prev_frame_gray, maxCorners=500, minDistance=7, blockSize=7, qualityLevel=quality_level)
    n_points = len(prev_points)
    line_colors = np.random.randint(0, 255, (n_points, 3))
    mask = np.zeros_like(prev_frame)
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
    point_holder = [prev_points[:, 0]]
    print('point holder0:', point_holder)
    result = []
    global selected_points 
    global selected_dist 
    global selected_id 
    selected_points=[]
    selected_dist=[]
    selected_id=[]
    for i in range(n_frames):
        if i==0:
            # Agarrar el proximo frame
            success, frame = capture.read()
            if not success:
                print(f"Error al leer el frame nro. {i} del video")
                break
            frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            points, _, _ = cv.calcOpticalFlowPyrLK(
                prev_frame_gray, frame_gray, prev_points, None, **lk_params)
            points_reverse, _, _ = cv.calcOpticalFlowPyrLK(
                frame_gray, prev_frame_gray, points, None, **lk_params)
            status = abs(points-points_reverse).reshape(-1, 2).max(-1) < tolerance
            
            tracked_points = points[status]
            prev_tracked_points = prev_points[status]
            line_colors = line_colors[status]
            for j, (current, prev) in enumerate(zip(tracked_points, prev_tracked_points)):
                a, b = current.ravel()
                c, d = prev.ravel()
                mask = cv.line(mask, (int(a), int(b)),
                               (int(c), int(d)), line_colors[j].tolist(), 2)
                frame = cv.circle(frame, (int(a), int(b)),
                                  5, line_colors[j].tolist(), -1)
            global image
            image = cv.add(frame, mask)
            cv_draw_text(image, (20, 20),
                         f'tracked points: {len(tracked_points)}')

            cv_draw_text(image, (20, 200),
                         'seleccione los puntos a trakear')
            cv_draw_text(image, (20, 150),
                         'CLICK AQUI PARA CONTINUAR')
            cv.imshow("track_points", image)


            #calling the mouse click event
            cv.setMouseCallback("track_points", click_event)
            global waitselect 
            waitselect=True
            while waitselect:
                cv.waitKey(0)
            print('status', status)
            for n in range(len(selected_points)):
                for i in range(len(prev_tracked_points)):
                    if selected_id[n]==-1:
                        if norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))<50:
                            selected_dist[n]=norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))
                            selected_id[n]=i
                    else:
                        if norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))<selected_dist[n]:
                            selected_dist[n]=norm(np.array(prev_tracked_points[i][0])-np.array(selected_points[n]))
                            selected_id[n]=i
        else:
            if i==2:
                # Agarrar el proximo frame
                success, frame = capture.read()
                if not success:
                    print(f"Error al leer el frame nro. {i} del video")
                    break
                frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                points, _, _ = cv.calcOpticalFlowPyrLK(
                    prev_frame_gray, frame_gray, prev_points, None, **lk_params)
                points_reverse, _, _ = cv.calcOpticalFlowPyrLK(
                    frame_gray, prev_frame_gray, points, None, **lk_params)
                status = abs(points-points_reverse).reshape(-1, 2).max(-1) < tolerance
                
                tracked_points = points[status]
                prev_tracked_points = prev_points[status]
                line_colors = line_colors[status]
                print('status0', status, selected_id, points)
                selected_id.sort(reverse=True)

                print('status0', point_holder)
                tracked_points=tracked_points[selected_id]
                prev_tracked_points=prev_tracked_points[selected_id]
                line_colors=line_colors[selected_id]
                points=points[selected_id]
                point_holder=[point_holder[-1][selected_id]]
                status=status[selected_id]

                print('status1', point_holder)
                for j, (current, prev) in enumerate(zip(tracked_points, prev_tracked_points)):
                    a, b = current.ravel()
                    c, d = prev.ravel()
                    mask = cv.line(mask, (int(a), int(b)),
                                   (int(c), int(d)), line_colors[j].tolist(), 2)
                    frame = cv.circle(frame, (int(a), int(b)),
                                      5, line_colors[j].tolist(), -1)
                image = cv.add(frame, mask)
                cv_draw_text(image, (20, 20),
                             f'tracked points: {len(tracked_points)}')

                cv.imshow("track_points", image)

                cv.waitKey(1)
                prev_frame_gray = frame_gray.copy()
                prev_points = tracked_points.reshape(-1, 1, 2)
                if not all(status):
                    temp = np.array(point_holder)
                    temp = np.swapaxes(temp, 0, 1)
                    temp = temp[status == False]
                    temp = np.swapaxes(temp, 1, 2)
                    result += temp.tolist()
                    point_holder = np.array(point_holder)[:, status].tolist()
                else:
                    point_holder.append(points[:, 0])

            else:
                # Agarrar el proximo frame
                success, frame = capture.read()
                if not success:
                    print(f"Error al leer el frame nro. {i} del video")
                    break
                frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                points, _, _ = cv.calcOpticalFlowPyrLK(
                    prev_frame_gray, frame_gray, prev_points, None, **lk_params)
                points_reverse, _, _ = cv.calcOpticalFlowPyrLK(
                    frame_gray, prev_frame_gray, points, None, **lk_params)
                status = abs(points-points_reverse).reshape(-1, 2).max(-1) < tolerance
                
                tracked_points = points[status]
                prev_tracked_points = prev_points[status]
                line_colors = line_colors[status]
                for j, (current, prev) in enumerate(zip(tracked_points, prev_tracked_points)):
                    a, b = current.ravel()
                    c, d = prev.ravel()
                    mask = cv.line(mask, (int(a), int(b)),
                                   (int(c), int(d)), line_colors[j].tolist(), 2)
                    frame = cv.circle(frame, (int(a), int(b)),
                                      5, line_colors[j].tolist(), -1)
                image = cv.add(frame, mask)
                cv_draw_text(image, (20, 20),
                             f'tracked points: {len(tracked_points)}')

                cv.imshow("track_points", image)

                cv.waitKey(1)
                prev_frame_gray = frame_gray.copy()
                prev_points = tracked_points.reshape(-1, 1, 2)
                if not all(status):
                    temp = np.array(point_holder)
                    temp = np.swapaxes(temp, 0, 1)
                    temp = temp[status == False]
                    temp = np.swapaxes(temp, 1, 2)
                    result += temp.tolist()
                    point_holder = np.array(point_holder)[:, status].tolist()
                else:
                    point_holder.append(points[:, 0])

    cv.destroyAllWindows()
    point_holder = np.array(point_holder)
    point_holder = np.swapaxes(point_holder, 0, 1)
    point_holder = np.swapaxes(point_holder, 1, 2)
    result += point_holder.tolist()
    return result


def track_points(video_file, quality_level=0.1, max_points=500, screen_region=None, tolerance=5):
    capture = cv.VideoCapture(video_file)
    n_frames = query_video_properties(video_file)['n_frames']
    print(n_frames)
    success, prev_frame = capture.read()
    if not success:
        print("Error al leer el primer frame del video")
        return None
    prev_frame_gray = cv.cvtColor(prev_frame, cv.COLOR_BGR2GRAY)
    prev_points = cv.goodFeaturesToTrack(
        prev_frame_gray, maxCorners=500, minDistance=7, blockSize=7, qualityLevel=quality_level)
    n_points = len(prev_points)
    line_colors = np.random.randint(0, 255, (n_points, 3))
    mask = np.zeros_like(prev_frame)
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
    point_holder = [prev_points[:, 0]]
    result = []
    for i in range(n_frames):
        # Agarrar el proximo frame
        success, frame = capture.read()
        if not success:
            print(f"Error al leer el frame nro. {i} del video")
            break
        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        points, _, _ = cv.calcOpticalFlowPyrLK(
            prev_frame_gray, frame_gray, prev_points, None, **lk_params)
        points_reverse, _, _ = cv.calcOpticalFlowPyrLK(
            frame_gray, prev_frame_gray, points, None, **lk_params)
        status = abs(points-points_reverse).reshape(-1, 2).max(-1) < tolerance
        tracked_points = points[status]
        prev_tracked_points = prev_points[status]
        line_colors = line_colors[status]
        for j, (current, prev) in enumerate(zip(tracked_points, prev_tracked_points)):
            a, b = current.ravel()
            c, d = prev.ravel()
            mask = cv.line(mask, (int(a), int(b)),
                           (int(c), int(d)), line_colors[j].tolist(), 2)
            frame = cv.circle(frame, (int(a), int(b)),
                              5, line_colors[j].tolist(), -1)
        image = cv.add(frame, mask)
        cv_draw_text(image, (20, 20),
                     f'tracked points: {len(tracked_points)}')
        cv.imshow("track_points", image)
        cv.waitKey(1)
        prev_frame_gray = frame_gray.copy()
        prev_points = tracked_points.reshape(-1, 1, 2)
        if not all(status):
            temp = np.array(point_holder)
            temp = np.swapaxes(temp, 0, 1)
            temp = temp[status == False]
            temp = np.swapaxes(temp, 1, 2)
            result += temp.tolist()
            point_holder = np.array(point_holder)[:, status].tolist()
        else:
            point_holder.append(points[:, 0])
    cv.destroyAllWindows()
    point_holder = np.array(point_holder)
    point_holder = np.swapaxes(point_holder, 0, 1)
    point_holder = np.swapaxes(point_holder, 1, 2)
    result += point_holder.tolist()
    return result

#ruta = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\40_60 laser 5.2 mW.avi"
ruta1 = "F:\\GASTON\\UBA\\Labo 5\\Practica 3 Pinzas opticas\\Arrastre_muestraE_"
ruta2=".avi"
files=['1','3']#,'B']
dens=['30%','30%','30%']#,'40%']
listcant=[5,2,0]
velx={}
times={}
colors=['r','b','g','y','c','m']

NEFECT=0.0014854258003362366
errNEFECT=6.718194656138224e-06

converpxtom=0.000000094339622


for file in files:
    plt.figure(figsize=(10,6))
    if file==1:
        pass
    else:
        if file=='9':
            toler=5
        elif file=='9':
            toler=10
        elif file=='9':
            toler=4
        else:
            toler=5
        ruta=ruta1+file+ruta2
        lista = track_selected_points(ruta, quality_level=0.10, max_points=10, screen_region=None, tolerance=toler)
        color=colors[files.index(file)]
        h0=0
        l0=1
        for elem in range(len(lista)):
            if len(lista[elem][0])>l0:
                h0=elem
                l0=len(lista[elem][0])


        velx[file]=[]
        times[file]=[]
        vprom=np.zeros(len(lista[h0][0]))

        for ind2 in range(len(lista)):

            vx=[]
            time1=[]
            for ind in range(len(lista[ind2][0])):
                if ind>0:
                    if ind<len(lista[ind2][0]):
                        vx.append((lista[ind2][0][ind]-lista[ind2][0][ind-1])*converpxtom/(1/15))
                        time1.append(ind*1/15)
                else:
                    vx.append(0)
                    time1.append(0)
            if len(vx)>=len(lista[h0][0]):
                vprom+=np.array(vx[:len(lista[h0][0])])
            else:
                vprom+=vx+list(np.zeros(len(lista[h0][0])-len(vx)))
            velx[file].append(vx)
            times[file].append(time1)

            plt.plot(time1,vx,'-o',ms=1,color=(np.random.random(),np.random.random(),np.random.random()))#,label=str(ind2)+'(%s)'%file)
        vprom/=len(lista)
        tprom=time1[:len(lista[h0][0])]
    maxind, xmax, ymax, rest=find_max_ancho(tprom,vprom,15,deltancho=0, ind0=0,ymin=0.5e-5, ymax=10e-5, expectedpeaks=0)
    print('máximos vprom', xmax, ymax)
    plt.plot(xmax,ymax,'ob',ms=4,label='promedio maxs(%s)'%file)
    plt.plot(tprom,vprom,'-b',linewidth=3,label='promedio (%s)'%file)

    plt.xlabel('Tiempo (s)')
    plt.ylabel('Velocidad (m/s)')
    plt.grid()
    plt.legend()
    plt.savefig('selected_mov_arrastre_E_compar2_file_%s.png'%file)
    plt.show()

'''

T=286.15
Kb=1.380649E-23
R=4.4E-6
a=0.2122065907
A=T*Kb*a/R
popt={}
perr={}
plt.figure(figsize=(10,6))
keysl=list(times.keys())
for key in keysl:
    color=colors[keysl.index(key)]
    x,y=times[key],r2Tarr[key]
    popt[key], pcov=curve_fit(lineal, x,y)
    perr[key]=np.sqrt(np.diag(pcov))
    xteo=np.linspace(x[0],x[-1],200)
    yteo=lineal(xteo, popt[key][0], popt[key][1])
    print('caso '+key+':  pendiente= (',popt[key][0],'+-',perr[key][0],') ; offset= (',popt[key][1],'+-',perr[key][1],')')
    print('n_effectivo = (',A/popt[key][0],'+-', (A/(popt[key][0]**2))*perr[key][0],') \n \n')
    
    plt.plot(x,y,'o%s'%color,ms=2,label=key+' '+dens[keysl.index(key)])
    plt.plot(xteo,yteo,'-%s'%color,label='ajuste: '+key+' '+dens[keysl.index(key)])
plt.xlabel('Tiempo (s)')
plt.ylabel('R^2')
plt.grid('R^2')
plt.legend()
plt.savefig('mov_brouwneano_ajuste_compar.png')
plt.show()

#%%
#Esto es para trabajar con los datos que me devuelva el algoritmo 


# Si las particulas son grandes el algoritmo de trackeo toma michos puntos significativos por particula.
# Esto agrupa los puntos trackeados en clusters y los promedia para obtener la trayectoria real de las particulas.
def process_points(points: List[np.ndarray], original_file, threshold=5, make_plot=False):
    def capture_time(p, t):
        return [[p[0][t], p[1][t]]]

    clustering_data = []
    for p in points:
        if len(p[0]) < 100:
            continue
        clustering_data += capture_time(p, 0)

    clustering_data = np.asarray(clustering_data)
    z = cluster.ward(pdist(clustering_data))
    n = cluster.fcluster(z, t=50, criterion='distance')
    n_clusters = np.max(n)

    if make_plot:
        plt.figure(1)

    cluster_indices = []
    for i in range(n_clusters+1):
        if not i in n:
            continue
        indices = np.abs(n - i)
        indices = np.where(indices == indices.min())[0]
        cluster_indices.append(indices)

        if make_plot:
            x, y = np.swapaxes(clustering_data[n == i], 0, 1)
            if len(x) < threshold:
                continue
            plt.plot(x, y, ".--")

    if make_plot:
        plt.xlim(0, 1280)
        plt.ylim(0, 1024)
        _, img = cv.VideoCapture(original_file).read()
        plt.imshow(img)
        plt.show()

    result = [None] * len(cluster_indices)
    for i, indices in enumerate(cluster_indices):
        max_len = np.max([len(points[k][0]) for k in indices])
        temp = [None] * len(indices)
        for j, n in enumerate(indices):
            l = max_len - len(points[n][0])
            temp[j] = np.pad(points[n], ((0, 0), (0, l)), constant_values=(0))
        temp = np.asarray(temp, dtype=float)
        result[i] = np.mean(temp, axis=0)

    if make_plot:
        plt.figure(1)
        for t in result:
            plt.plot(t[0], t[1])
        plt.show()

    for t in result:
        dx = np.abs(np.diff(t[0]))
        dy = np.abs(np.diff(t[1]))
        dr2 = dx**2 + dy**2
        mean_dr2 = np.mean(dr2)
        std_dr2 = np.std(dr2)
        index = np.where(dr2 > mean_dr2 + 20 * std_dr2)[0]
        if len(index) != 0 and make_plot:
            plt.figure(1)
            plt.plot(t[0][index[0]:], t[1][index[0]:], "-.", color="slateblue")
            plt.plot(t[0][index[0]:], t[1][index[0]:], "-.", color="orange")
            plt.show()

    return result

procesados = process_points(lista, ruta)

#%%
# esto es para seguir procesando si es que tengo algunas cosas extra
proc = process_points(procesados, ruta)
proce =  process_points(proc, ruta)

#%%

#Quiero ver que data me esta guardando en la lista y asi decidir cuales son las listas que me interesan
for i in range(0, len(lista)):
    plt.figure(1)
    plt.plot(lista[i][0], lista[i][1])
    plt.show()
    
for i in range(0, len(proce)):
    plt.figure(2)
    plt.plot(proce[i][0], proce[i][1])
    plt.show()
    
for i in range(0, len(proc)):
    plt.figure(3)
    plt.plot(proc[i][0], proc[i][1])
    plt.show()
    
for i in range(0, len(procesados)):
    plt.figure(4)
    plt.plot(procesados[i][0], procesados[i][1])
    plt.show()
#%%
#aca analizo uno por uno que listas son, voy cambiando el k y lo comparo con la figura(4) (o la que este analizando)
plt.figure(5)
k = 4
plt.plot(procesados[k][0], procesados[k][1])
plt.xlim(0, 1300)
plt.ylim(0, 1024)
plt.show()

#%%
#Una vez que elija que data guardar lo guardo con pandas
#para guardar los datos 
df = pd.DataFrame(lista)
df.to_csv('datos.csv', index = False)

for i in range(3,5):
    df_procesados = pd.DataFrame(procesados[i])
    df_procesados.to_csv(f'procesados {i}.csv', index = False)

hola = pd.read_csv('procesados 1.csv') #para abrir los datos

'''