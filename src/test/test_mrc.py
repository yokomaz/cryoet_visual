from cryoet_visual.io.mrc import load_tomogram

tomogram, mean, std = load_tomogram("/Users/xiangruchen/Desktop/projects/cryoet_tomogram/visualize/02122021_BrnoKrios_Arctis_lam3_pos4_full_projXY.mrc")

print(f"Tomogram shape:      {tomogram.shape} \n Center slice mean:   {mean:.6f} \n Center slice std:    {std:.6f}")