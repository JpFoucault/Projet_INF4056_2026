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
        centres = None
        for t,raw in enumerate(reader):
            frame=np.asarray(raw,dtype=np.uint8)[...,:3]
            h,w=frame.shape[:2]
            # TODO 1 : améliorer / restaurer les intensités utiles.
            newframe = frame
            
            for i in range(frame.shape[2]) :
                newframe[:,:,i] = filters.median(newframe[:,:,i], footprint=np.ones((3,3),bool))
                newframe[:,:,i] = filters.gaussian(newframe[:,:,i], sigma=1.0, preserve_range=True)
                disk2 = morphology.disk(2)
                close2 = morphology.closing(newframe[:,:,i],disk2)
                closeopen2 = morphology.opening(close2,disk2)
                newframe[:,:,i] = closeopen2
            restored=newframe
            # TODO 2 : segmenter les objets visibles ; IDs à maintenir dans le temps.
            instances=np.zeros((h,w),dtype=np.uint8)

            X = restored.reshape(-1, 3)
            lab = color.rgb2lab(X).reshape(-1, 3)
            if centres is None:
                kmeans = KMeans(n_clusters=5, random_state=0, n_init=10)
            else:
                kmeans = KMeans(n_clusters=5, init=centres, n_init=1)
            labels = kmeans.fit_predict(lab)              # (H*W,)
            centres = kmeans.cluster_centers_

            centres_rgb = np.clip(color.lab2rgb(centres.reshape(1, -1, 3)), 0, 1)[0]   # float 0-1
            centres_u8 = (centres_rgb * 255).round().astype(np.uint8)                  # uint8 0-255
            print(np.bincount(labels))     # nombre de pixels par groupe, tu dois voir 4 valeurs
            print(centres_u8)              
            restored = centres_u8[labels].reshape(h, w, 3) 
            # TODO 3 : estimer pour chaque ID le centre (x,y) ; -1 en cas d'échec.
            print("h, w :", h, w)

            centers={ident:(-1.0,-1.0) for ident in range(1,5)}
            for label in range(5):
                if label == 0 :
                    continue
                mask = labels.reshape(h,w)[:,:] == label
                dist = ndi.distance_transform_edt(mask) 
                points = feature.peak_local_max(dist, labels=mask,num_peaks=1)
                print("points :", points)
                if points.shape[0] != 1 :
                    print("ERROR : SKIP")
                else :
                    centers[label] = (float(points[0][1]),float(points[0][0]))
            print("centers :", centers)

            writer.append_data(restored)
            masks.append(instances)
            for ident in range(1,5):
                x,y=centers[ident]
                rows.append((t,ident,float(x),float(y)))
                    
            
    finally:
        reader.close()
        writer.close()
    with open(output_csv_path,'w',newline='',encoding='utf-8') as f:
        csvwriter=csv.writer(f)
        csvwriter.writerow(['frame','id','x','y'])
        csvwriter.writerows(rows)
    np.savez_compressed(output_masks_path,instances=np.stack(masks,axis=0))
    return True
