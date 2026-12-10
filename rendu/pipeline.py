"""Squelette minimal exécutable du projet INF4056 2026.

Il prend en charge les entrées/sorties. En l'état, il ne résout PAS le projet :
- le résultat vidéo est une simple copie de l'entrée,
- aucun objet n'est détecté,
- les masques sont vides.

À compléter : restauration, segmentation, localisation et suivi.
"""
from __future__ import annotations
from pathlib import Path
import csv
import imageio.v2 as imageio
import numpy as np
from skimage import feature, segmentation, filters, morphology, color
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
import time
from sklearn.base import clone

def process_video(input_video_path, output_video_path,
                  output_csv_path, output_masks_path) -> bool:
    reader=imageio.get_reader(str(input_video_path),format='FFMPEG')
    fps=float(reader.get_meta_data().get('fps',25))
    Path(output_video_path).parent.mkdir(parents=True,exist_ok=True)
    Path(output_csv_path).parent.mkdir(parents=True,exist_ok=True)
    Path(output_masks_path).parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    masks=[]
    writer=imageio.get_writer(str(output_video_path),format='FFMPEG',mode='I',
        fps=fps,codec='libx264',pixelformat='yuv420p',quality=8,
        macro_block_size=1)
    try:
        timers = [[],[],[],[],[],[]]
        centres = None
        for t,raw in enumerate(reader):
            frame=np.asarray(raw,dtype=np.uint8)[...,:3]
            h,w=frame.shape[:2]

            # TODO 1 : améliorer / restaurer les intensités utiles.

            timers[0].append(time.perf_counter())

            # Median couleur par couleur
            for i in range(frame.shape[2]) :
                frame[:,:,i] = filters.median(frame[:,:,i], footprint=np.ones((3,3),bool))

            timers[1].append(time.perf_counter())

            #MASK pour enlever le blanc
            mask = np.sum(frame, axis = 2) 
            frame[mask > 700] = 0

            restored_score=frame.copy()
            restored_use=frame.copy()

            #openclose pour la version USE
            mask = restored_use.max(axis=2) > 50
            r = 5
            mask = morphology.closing(mask, morphology.disk(r))   # bouche les trous
            mask = morphology.opening(mask, morphology.disk(r))   # enlève les points isolés
            restored_use[~mask] = 0


            timers[2].append(time.perf_counter())

            # TODO 2 : segmenter les objets visibles ; IDs à maintenir dans le temps.
            instances=np.zeros((h,w),dtype=np.uint8)
            # conversion
            X = restored_use.reshape(-1, 3)
            X_score = restored_score.reshape(-1, 3)
            lab = color.rgb2lab(X).reshape(-1, 3)
            lab_score = color.rgb2lab(X_score).reshape(-1, 3)

            # kmeans pour USE, labelsde séparation finaux
            if centres is None:
                kmeans = KMeans(n_clusters=5, random_state=0, n_init=10)
            else:
                kmeans = KMeans(n_clusters=5, init=centres, n_init=1)
            kmeans_score = clone(kmeans)
            labels = kmeans.fit_predict(lab)              # (H*W,)
            centres = kmeans.cluster_centers_
            instances = labels.reshape((h,w))

            timers[3].append(time.perf_counter())

            # SCORE : affinage final de la vidéo en fixant les valeurs
            labels_score = kmeans_score.fit_predict(lab_score)              # (H*W,)
            centres_score = kmeans_score.cluster_centers_
            # reconversion
            centres_scores_rgb = np.clip(color.lab2rgb(centres_score.reshape(1, -1, 3)), 0, 1)[0]   # float 0-1
            # save les instances
            ### définir au centre la couleur du cluster (mauvais pour le score donc désactivé)
            centres_scores_u8 = (centres_scores_rgb * 255).round().astype(np.uint8)                  # uint8 0-255
            label_img = labels_score.reshape(h, w)
            restored_score = centres_scores_u8[label_img]

            timers[4].append(time.perf_counter())


            # TODO 3 : estimer pour chaque ID le centre (x,y) ; -1 en cas d'échec.
            centers={ident:(-1.0,-1.0) for ident in range(1,5)}

            #parcourir les objets et récupérer leur centre grace aux labels
            for label in range(5):
                if label == 0 :
                    continue
                mask = labels.reshape(h,w)[:,:] == label
                dist = ndi.distance_transform_edt(mask) 
                points = feature.peak_local_max(dist, labels=mask,num_peaks=1)
                #print("points :", points)
                if points is not None and points.shape[0] == 1:
                    centers[label] = (float(points[0][1]),float(points[0][0]))
                else :
                    print("ERROR POINT :", points)

            timers[5].append(time.perf_counter())

            #save de base
            writer.append_data(restored_score)
            masks.append(instances)
            for ident in range(1,5):
                x,y=centers[ident]
                rows.append((t,ident,float(x),float(y)))
                
        print(
            f"median  : {sum(timers[1]) - sum(timers[0]):8.3f} s\n"
            f"mask    : {sum(timers[2]) - sum(timers[1]):8.3f} s\n"
            f"kmeans  : {sum(timers[3]) - sum(timers[2]):8.3f} s\n"
            f"centres : {sum(timers[4]) - sum(timers[3]):8.3f} s\n"
            f"dist    : {sum(timers[5]) - sum(timers[4]):8.3f} s"
        )            
    finally:
        reader.close()
        writer.close()
    with open(output_csv_path,'w',newline='',encoding='utf-8') as f:
        csvwriter=csv.writer(f)
        csvwriter.writerow(['frame','id','x','y'])
        csvwriter.writerows(rows)
    np.savez_compressed(output_masks_path,instances=np.stack(masks,axis=0))
    return True
