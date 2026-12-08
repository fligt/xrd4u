import h5py 
import re 
import numpy as np 

def extract_diffmap(h5_file, rotate=True, verbose=False): 
    '''Extract diffraction map `diffmap` and `two_theta` arrays from `h5_file`

    Returns: `two_theta`, `diffmap`
    '''

    INTENSITY_PTRN = '.*eiger_diffmap.*intensity$' # should match both batches
    TWOTHETA_PTRN = '.*eiger_diffmap.*2th$' # idem 
    TRANSPOSE = [1, 0, 2] # rotate 90 degrees to match microscopy images

    with h5py.File(h5_file, mode='r') as fh: 

        list_of_names = []
        fh.visit(list_of_names.append)

        # slightly elaborate way to select correct 
        # datasets for both first and second batch  
        intensity_name = None
        two_theta_name = None
        for i, name in enumerate(list_of_names): 
            if re.match(INTENSITY_PTRN, name): 
                intensity_name = name 
            if re.match(TWOTHETA_PTRN, name): 
                two_theta_name = name 

        assert intensity_name, f'Can not find dataset with pattern "{INTENSITY_PTRN}" in {h5_file}:\n\n {list_of_names}'  
        assert two_theta_name, f'Can not find dataset with pattern "{TWOTHETA_PTRN}" in {h5_file}:\n\n {list_of_names}'  

        # read datasets 
        diffmap = np.array(fh[intensity_name]) 
        two_theta = np.array(fh[two_theta_name])

        # rotate map 
        if rotate: 
            diffmap = diffmap.transpose(TRANSPOSE) 

        if verbose: 
            print(f'Extracted:\n"{two_theta_name}": shape={two_theta.shape}\n"{intensity_name}": shape={diffmap.shape}')

    return two_theta, diffmap  
