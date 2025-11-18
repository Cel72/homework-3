from scipy.linalg import eigh
import numpy as np
import matplotlib.pyplot as plt

def load_and_center_dataset(filename):
    # Your implementation goes here!
    x = np.load(filename)
    center = x- np.mean(x, axis=0)
    return center.astype(float)

def get_covariance(dataset):

    Sum = np.dot(np.transpose(dataset), dataset)/(1/(len(dataset) - 1))

    return Sum

def get_eig(S, m):
    # get eigenvalues and eigenvectors
    w,v = eigh(S, subset_by_index=[len(S)-m, len(S) - 1])
    # sort descending order
    w = np.diag(w[::-1])
    v = v[:,::-1]
    return w, v

def get_eig_prop(S, prop):
    # Your implementation goes here!
    # get eigenvalues and eigenvectors
    w, v = eigh(S)
    # sort in descending order
    w = w[::-1]
    v = v[:, ::-1]
    # compute sum, cumlative sum and idx
    total = np.sum(w)
    c_sum = 0
    idx = 0
    for value in w:
        c_sum += value
        if c_sum/total >= prop:
            idx = idx + 1
            break
        idx = idx + 1
        
    #idx = idx + 1
    # return idx components of eigenvalues and eigenvectors
    w = np.diag(w[:idx])
    v = v[:,:idx]
    return w, v


def project_image(image, U):
    # Your implementation goes here!
    a_ij = np.dot(np.transpose(U),image)
    pca = np.dot(U, a_ij)
    return pca

def display_image(orig, proj):
    # Your implementation goes here!
    # Please use the format below to ensure grading consistency
    # reshape the image 64x64
    orig_reshape = np.transpose(np.reshape(orig, (64,64)))
    proj_reshape = np.transpose(np.reshape(proj, (64,64)))
    fig, (ax1, ax2) = plt.subplots(figsize=(9,3), ncols=2)
    ax1.set_title('Original')
    ax2.set_title('Projection')
    orig_img = ax1.imshow(orig_reshape, aspect='equal')
    fig.colorbar(orig_img, ax=ax1)
    proj_img = ax2.imshow(proj_reshape, aspect='equal')
    fig.colorbar(proj_img, ax=ax2,location='right')

    return fig, ax1, ax2
