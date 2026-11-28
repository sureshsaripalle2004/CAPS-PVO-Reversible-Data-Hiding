import numpy as np, os
from PIL import Image
S='/tmp/sti/standard_test_images'; K='/tmp/kodak/PhotoCD_PCD0992'
def rgb2gray_matlab(a):
    a=a[...,:3].astype(np.float64)
    g=0.298936021293775*a[...,0]+0.587043074451121*a[...,1]+0.114020904255103*a[...,2]
    return np.floor(g+0.5).clip(0,255).astype(np.uint8)
def load(f):
    a=np.array(Image.open(f)) if not f.endswith('.tif') else None
    if a is None:
        import tifffile; a=tifffile.imread(f)
    if a.ndim==3 and a.shape[2]==2: a=a[...,0]
    if a.ndim==3: a=rgb2gray_matlab(a)
    return a.astype(np.uint8)
def standard():
    d={'Lena':load(f'{S}/lena_gray_512.tif'),'Barbara':np.array(Image.open(f'{S}/barbara.bmp').convert('L')),
       'Boat':load(f'{S}/boat.png'),'Lake':load(f'{S}/lake.tif'),'Peppers':load(f'{S}/peppers_gray.tif')}
    return d
def kodak():
    return {f'kodim{i:02d}':rgb2gray_matlab(np.array(Image.open(f'{K}/{i:02d}.png'))) for i in range(1,25)}
PAPER_STD={'Lena':(61.60,57.85),'Barbara':(61.46,57.63),'Boat':(59.57,55.19),'Elaine':(59.73,54.57),'Lake':(61.23,56.26),'Peppers':(60.08,56.11)}
PAPER_FEC={'Lena':(61.57,57.70),'Barbara':(61.41,57.56),'Boat':(59.58,55.06),'Elaine':(59.22,54.33),'Lake':(61.05,55.80),'Peppers':(60.08,56.06)}
PAPER_KODAK=[64.43,64.83,66.10,64.80,63.66,66.79,65.85,60.32,64.53,63.58,66.12,65.58,59.50,63.31,63.34,65.86,64.89,61.66,64.03,55.57,64.58,63.61,64.82,60.04]

# Table 5 of He et al. (JISA 2025): PSNR at 10,000 bits on Kodak, columns [51], [43], [44], Pro-2D
KODAK_T5 = {
 1:(62.47,63.90,64.39,64.43), 2:(64.30,64.68,64.95,64.83), 3:(65.62,66.07,66.07,66.10), 4:(63.96,64.50,64.58,64.80),
 5:(61.38,62.14,63.34,63.66), 6:(65.89,67.25,67.12,66.79), 7:(65.26,65.61,65.74,65.85), 8:(56.84,57.67,58.01,60.32),
 9:(63.77,64.43,64.49,64.53),10:(62.72,63.22,63.33,63.58),11:(65.33,65.91,65.90,66.12),12:(64.58,65.31,65.33,65.58),
13:(54.87,57.04,57.55,59.50),14:(61.62,62.46,63.01,63.31),15:(63.69,63.23,62.97,63.34),16:(65.34,65.58,65.72,65.86),
17:(64.12,64.60,64.64,64.89),18:(60.27,61.41,61.54,61.66),19:(63.57,63.92,64.13,64.03),20:(55.45,55.07,54.87,55.57),
21:(63.78,64.40,64.41,64.58),22:(62.68,63.41,63.52,63.61),23:(64.53,64.65,64.56,64.82),24:(59.44,59.53,59.41,60.04)}
