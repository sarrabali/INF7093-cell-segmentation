from skimage.data import cells3d as c3d
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2gray # pour faire le seuillage on doit convertir l'image en mode gris
from skimage.filters import  threshold_otsu
import scipy.ndimage




cell_img = np.stack((c3d()[20,1],c3d()[36,1]/2,c3d()[30,0]), axis=2)

# 1- utiliser un filtre  pour lisser l'image et reduire le bruit
#1.1 conversion en niveau de gris
image_gris = rgb2gray(cell_img)
#application de filtre gaussien sur l'image
image_gaussien = scipy.ndimage.gaussian_filter(image_gris, sigma=1.5)


# 2- application du seuillage pour faire la segmentation de l'image
#2.1calculer le seuillage global d'otsu et l'application sur l'image
threshold= threshold_otsu(image_gaussien)
image_seuil = image_gaussien > threshold

#3 remplir les trous dans les cellules
image_rempli = scipy.ndimage.binary_fill_holes(image_seuil)

#4 appliquer les operations morphologique pour ameliorer les resultats
#creation de la matrice structurelle
cercle = np.array([[0,1,1,1,0],
                   [1,1,1,1,1],
                   [0,1,1,1,0],
                   [1,1,1,1,1],
                   [0,1,1,1,0]])
#4.1 application de fermeture
image_fermeture = scipy.ndimage.binary_closing(image_rempli, structure=cercle)
#4.2 application de l'ouverture
image_ouverture = scipy.ndimage.binary_opening(image_fermeture, structure=cercle)   

# affichage des resulats:
plt.figure(figsize=(12,8))
plt.subplot(2,4,1); plt.title('Image originale'); plt.imshow(cell_img/cell_img.max());plt.axis('off')
plt.subplot(2,4,2); plt.title('Image en gris'); plt.imshow(image_gris, cmap='gray');plt.axis('off')
plt.subplot(2,4,3); plt.title('Image lissée'); plt.imshow(image_gaussien/image_gaussien.max(), cmap='gray');plt.axis('off')
plt.subplot(2,4,4); plt.title('Image seuillée'); plt.imshow(image_seuil, cmap='gray');plt.axis('off')
plt.subplot(2,4,5); plt.title('Image remplie'); plt.imshow(image_rempli, cmap='gray');plt.axis('off')
plt.subplot(2,4,6); plt.title('Après fermeture'); plt.imshow(image_fermeture, cmap='gray');plt.axis('off')
plt.subplot(2,4,7); plt.title('Après ouverture'); plt.imshow(image_ouverture, cmap='gray');plt.axis('off')
plt.show()



