#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 30 11:42:46 2024

@author: Jinning Liang @ICC, Durham; Fangzhou Jiang @KIAA, Peking University

decomposition2.py: decomposition.py with four additions
(bar, counter-rotating disc, bulge with net rotation, a0 of the thin disc)

Steps
    0. kinematics of the stars                                -> get_kinematics
    1. bar: stars on bar orbits                               -> select_bar
    2. counter-rotating disc: retrograde peak of circularity  -> select_counter_disc
    3. energy threshold Ecut of the stars that are left       -> get_Ecut
    4. bulge below Ecut (it may rotate), stellar halo above   -> find_mirror_point, assign_label
    5. the stars that are left: thin and thick disc           -> get_etacut, assign_label
    6. a0 of the thin disc                                    -> get_a0
    7. membership and kinematics, returned and saved          -> decompose_galaxy

Labels: Bulge=1, Halo=2, Thin Disc=3, Thick Disc=4, Bar=5, Counter-rotating Disc=6

Usage
-----
    import constants as cons          #set cons.z, cons.epsilon, cons.Lbox ... as for decomposition.py
    import decomposition2 as de2

    #all steps at once
    result=de2.decompose_galaxy(subhalo_data,particle_data,savename="decomposition_%d.npz"%ID)

    #or step by step
    jzojc_s,jpojc_s,eb_s,pos_s,vel_s,mass_s,decom_mask,TUratio_s=de2.get_kinematics(subhalo_data,particle_data,RmaxoRhalf=5)
    selected=decom_mask!=-99                 #stars selected by get_kinematics
    bar_mask,bar_info=de2.select_bar(subhalo_data,particle_data,decom_mask)
    bar_s=bar_mask[selected]                 #same order as eb_s, jzojc_s, mass_s
    counter_s,counter_info=de2.select_counter_disc(jzojc_s,mass_s,bar_mask=bar_s)
    left=~(bar_s|counter_s)
    Ecut=de2.get_Ecut(eb_s[left],mass_s[left])
    low=left&(eb_s<=Ecut)
    eps0,kind,smooth=de2.find_mirror_point(jzojc_s[low],mass_s[low])
    eta_cut=de2.get_etacut(jzojc_s,jpojc_s,eb_s,mass_s,Ecut,smoothing=True,sigma=1,bar_mask=bar_s,counter_mask=counter_s,eps0=eps0)
    decomposition=de2.assign_label(eb_s,jzojc_s,mass_s,Ecut,eta_cut,bar_mask=bar_s,counter_mask=counter_s,eps0=eps0)
    a0=de2.get_a0(jzojc_s,mass_s,decomposition,eta_cut)
    decom_mask[selected]=decomposition       #membership of all stellar particles of the subhalo

Units: kpc, kpc/Gyr, Msun, Gyr.
"""


#------Package import------
#One can change the path for your simulation
#Some package might be useless


import numpy as np

#interpolation
from scipy.interpolate import interp1d
from scipy.interpolate import UnivariateSpline
#smoothing
from scipy import ndimage
#Potential estimation
from pytreegrav.frontend import ConstructTree, Potential,PotentialTarget,Accel,AccelTarget
#Algorithms for decomposing discs
from sklearn.mixture import GaussianMixture as GMM
from intersect import intersection
#constant control
import constants as cons
from astropy.cosmology import FlatLambdaCDM
from sphviewer.tools import QuickView

#------Additional packages for decomposition2------
import math
#orbits of the bar step
from numba import njit, prange
from scipy.interpolate import CubicSpline
#smoothing of the circularity distribution (mirror point, counter-rotating disc)
from scipy.ndimage import gaussian_filter1d
#fit of the thin disc
from scipy.special import exp1
from scipy.optimize import minimize_scalar


#plot decomposition
import matplotlib
import matplotlib.pyplot as plt
plt.style.use(["default"])

matplotlib.rc( 'lines', linewidth=3 )
matplotlib.rc( 'font', family='monospace', weight='normal', size=16 )

c_frame = (0,0,0,.8)
for tick in 'xtick', 'ytick':
    matplotlib.rc( tick+'.major', width=2, size=8)
    matplotlib.rc( tick+'.minor', width=1.5, size=4, visible=True )
    matplotlib.rc( tick, color=c_frame, labelsize=15, direction='in' )
matplotlib.rc( 'xtick', top=True )
matplotlib.rc( 'ytick', right=True )
matplotlib.rc( 'axes', linewidth=2.5, edgecolor=c_frame, labelweight='normal' )
matplotlib.rc( 'grid', color=c_frame )
matplotlib.rc( 'patch', edgecolor=c_frame )


import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator, LinearLocator, AutoMinorLocator,StrMethodFormatter

#------Auxcilary functions------
def gsoft(z):
    """
    Compute the softening length epsilon [kpc] (this is for TNG50)
    
    Parameters
    ----------
    z : array_like or float
        The redshift for calculating softening length
        
    Returns
    ----------
    epsilon : array_like or float
        softening length epsilon at this redshift [kpc]
    """

    if z<=1:
        epsilon=cons.epsilon
    elif z>1:
        epsilon=cons.epsilon/(1+z)
    return epsilon
    

def smooth_curve(x,y,sigma=1):
    """
    Function for smoothing curves
    
    Parameters
    ----------
    x : array_like
        array of shape (N,) storing x-axis of the curve
    y : array_like
        array of shape (N,) storing y-axis of the curve
    sigma: float
        smoothing level, higher sigma means more smoothing
        
    Returns
    ----------
    x_g1d : array_like
        array of shape (N,) storing smoothed x-axis of the curve
    y_g1d : array_like
        array of shape (N,) storing smoothed y-axis of the curve
    """

    # convert both to arrays
    x_sm = np.array(x)
    y_sm = np.array(y)

    
    x_g1d = ndimage.gaussian_filter1d(x_sm, sigma)
    
    if len(y_sm.shape)>1:
        y_g1d=[]
        for i in y_sm:
            y_g1d.append(ndimage.gaussian_filter1d(i, sigma))
        y_g1d=np.array(y_g1d)
    
    else:
        y_g1d = ndimage.gaussian_filter1d(y_sm, sigma)
    
    return x_g1d,y_g1d


def format_particles(coords,center):
    """
    center the particle coordinates on (0,0,0) and account for PBCs
    
    Parameters
    ----------
    center : array_like
        array of shape (3,) storing the coordinates of the
        center of the particle distribution [kpc]
    coords :  array_like
        array of shape (nptcls, 3) storing the coordinates of the
        particles [kpc]
    Lbox : array_like
        length 3-array giving the box size in each dimension [kpc]
    Returns
    ----------
    coords : numpy.array
        array of shape (nptcls, 3) storing the centered particle 
        coordinates [kpc]
    """
    Lbox=cons.Lbox #Box size in simulation in unit of kpc

    dx = coords[:,0] - center[0]
    dy = coords[:,1] - center[1]
    dz = coords[:,2] - center[2]

    # x-coordinate
    mask = (dx > Lbox[0]/2.0)
    dx[mask] = dx[mask] - Lbox[0]
    mask = (dx < -Lbox[0]/2.0)
    dx[mask] = dx[mask] + Lbox[0]

    # y-coordinate
    mask = (dy > Lbox[1]/2.0)
    dy[mask] = dy[mask] - Lbox[1]
    mask = (dy < -Lbox[1]/2.0)
    dy[mask] = dy[mask] + Lbox[1]

    # z-coordinate
    mask = (dz > Lbox[2]/2.0)
    dz[mask] = dz[mask] - Lbox[2]
    mask = (dz < -Lbox[2]/2.0)
    dz[mask] = dz[mask] + Lbox[2]

    # format coordinates
    coords = np.vstack((dx,dy,dz)).T

    return coords

def M(coord,mass,R):
    """
    Calculate the enclosed mass (assuming spherical symmetry)
    
    Parameters
    ----------
    coord : array_like
        array of shape (N,3) storing the coordinates of the particle [kpc]
    mass : array_like
        array of shape (N) storing the mass of the particle [Msun]
    R : float
        the radius for calculating enclosed mass [kpc]
        
        
    Returns
    ----------
    enclosed mass : float
        the enclosed mass within radius R [Msun]
    """
    r=np.sqrt(np.sum(coord**2,axis=1))
    msk = r < R
    m = mass[msk]
    
    return m.sum()



def align_coordinates_with_angular_momentum(coordinates, j_direc):
    """
    Align coordinates of stellar particles, which makes their z-axis with the
    direction of total angularmomentum
    
    Parameters
    ----------
    coordinates : array_like
        array of shape (N,3) storing the coordinates of the particle [kpc]
    j_direc :  unit vector of total angular momentum [kpc^2/Gyr]
        
        
    Returns
    ----------
    transformed_coordinates : : array_like
        array of shape (N,3) storing the aligned coordinates of the particle [kpc]
    """
    
    # Normalize the total angular momentum to get the new z-axis
    z_axis = j_direc
    
    # Calculate the other two axes of the new coordinate system using cross products
    x_axis = np.cross([0, 0, 1], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    
    # Construct the transformation matrix from the original coordinate system to the new coordinate system
    transformation_matrix = np.vstack((x_axis, y_axis, z_axis)).T
    
    # Transform the coordinates to the new coordinate system
    transformed_coordinates = np.dot(coordinates, transformation_matrix)
    
    return transformed_coordinates


#used by select_counter_disc (step 2) and find_mirror_point (step 4)
def smoothing_width(jzojc,masses):
    """
    Width of the Gaussian used to smooth the circularity distribution
    before looking for a peak, an inflection point or a valley

        h = (4/5)**(1/7) * std(eps) * N_eff**(-1/7),   N_eff = sum(m)**2 / sum(m**2)

    This is the normal-reference rule for estimating the slope of a
    distribution. Nothing is chosen by hand.

    Parameters
    ----------
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of the stars
    masses : array_like
        array of shape (N,) storing the mass of the stars [Msun]

    Returns
    ----------
    h : float
        smoothing width, in units of circularity
    """
    jzojc=np.asarray(jzojc,dtype=float)
    masses=np.asarray(masses,dtype=float)

    #effective number of stars
    n_eff=masses.sum()**2/(masses**2).sum()
    #mass-weighted standard deviation of the circularity
    mean=np.average(jzojc,weights=masses)
    std=np.sqrt(np.average((jzojc-mean)**2,weights=masses))

    return (4.0/5.0)**(1.0/7.0)*std*n_eff**(-1.0/7.0)



#------Decomposition functions------
#------Step 0: kinematics------
def get_kinematics(subhalo_data,particle_data,RmaxoRhalf=5):
    """
    Calculate the phase-space coordinates and other dynamical quantites
    for galaxy with specific ID and snapshot
    One can add more quantities into consideration
    
    Note that all unit are peculiar not comoving
    
    Parameters
    ----------
    subhalo_data : dict_like
        dictionary storing subhalo properties including 
        "SubhaloPos" -- array of shape (1,3) storing the position of subhalo [kpc],
        "SubhaloVel" -- array of shape (1,3) storing the velocity of subhalo [kpc/Gyr],
        "SubhaloHMR" -- a float storing half-stellar-mass radius of subhalo [kpc]
        "SubhaloLenType" -- array of shape (1,3) storing the total number of gas, dark matter 
                            and stellar particles in this subhalo [1]
                            
    particle_data : dict_like
        dictionary storing subhalo properties including
        "PartType0" -- sub-dictionary storing properties of gas particles
        "PartType1" -- sub-dictionary storing properties of dark matter particles
        "PartType4" -- sub-dictionary storing properties of stellar particles
        In each sub-dictionary, properties below are saved
            "Coordinates" -- array of shape (N,3) storing the positions of gas, dark matter of stellar particles [kpc],
            "Velocities" -- array of shape (N,3) storing the velocities of gas, dark matter of stellar particles [kpc/Gyr],
            "Masses" -- array of shape (N,) storing the masses of gas, dark matter of stellar particles [Msun]
            
        In addition, the formation time of stars might be used to exclude wind particles in some simulation
        "StellarFormationTime" -- array of shape (N,) storing the formation scale factor stellar particles 
                                    (>0 means real stellar particles) [1]
        
    RmaxoRhalf : The maximal distance for stellar particles in the calculation,
                 which scaled by half-stellar-mass radius (Default value: 5)
    
    Returns
    ----------
    jzojc_s : array_like
        array of shape (N,) storing the circularity (j_z/j_c) of the
        selected stellar particles
    jpojc_s : array_like
        array of shape (N,) storing the polarity (j_p/j_c) of the
        selected stellar particles
    eb_s : array_like
        array of shape (N,) storing the binding energy (T+U) scaled by 
        absolute minimum of the selected stellar particles
    pos_s : array_like
        array of shape (N,3) storing the re-centered position of the 
        selected stellar particles [kpc]
    vel_s : array_like
        array of shape (N,3) storing the velocity of the 
        selected stellar particles [kpc/Gyr]
    mass_s : array_like
        array of shape (N,) storing the stellar mass of 
        the selected stellar particles [Msun]
    """
    z=cons.z
    
    #-----------load data-----------
    #load subhalo data
    #obtain galaxy position [kpc]
    galaxy_center_coord = subhalo_data["SubhaloPos"]
    #obtain galaxy velocity [km/s]
    galaxy_center_vel = subhalo_data["SubhaloVel"]
    #obtain half-stellar-mass radius [kpc]
    hmr = subhalo_data["SubhaloHMR"]
    #number of dm particles
    dm_count=subhalo_data["SubhaloLenType"][1]
    #number of stellar particles
    star_count=subhalo_data["SubhaloLenType"][2]
    #number of gas particles
    gas_count=subhalo_data["SubhaloLenType"][0]
    
    
    #stellar particles
    stellar_particles=particle_data["PartType4"]
    #dm particles
    dm_particles=particle_data["PartType1"]
    #gas particles
    gas_particles=particle_data["PartType0"]
    
    
    #obtain re-centered position [kpc]
    dm_pos = format_particles(dm_particles["Coordinates"],galaxy_center_coord)
    #obtain dm velocity [km/s]
    dm_vel = dm_particles["Velocities"]-galaxy_center_vel
    #obtain dm mass
    dm_mass = dm_particles["Masses"]
    
    #if there is gas in this subhalo, obtain position, velocity and mass for
    #gas using similar way
    if gas_count!=0:
        gas_pos = format_particles(gas_particles["Coordinates"],galaxy_center_coord)
        gas_vel = gas_particles["Velocities"]-galaxy_center_vel
        gas_mass = gas_particles["Masses"]

    #obtain position, velocity and mass for stars using similar way
    stars_pos = format_particles(stellar_particles["Coordinates"],galaxy_center_coord)
    stars_vel = stellar_particles["Velocities"]-galaxy_center_vel
    stars_mass = stellar_particles["Masses"]
    
    #decomposition labels for all particles
    decom_mask=np.zeros(len(stars_mass))-99.
    
    #obtain position, velocity and mass for all particles
    if gas_count!=0:
        pos=np.array(list(dm_pos)+list(gas_pos)+list(stars_pos))
        vel=np.array(list(dm_vel)+list(gas_vel)+list(stars_vel))
        mass=np.array(list(dm_mass)+list(gas_mass)+list(stars_mass))
    else:
        pos=np.array(list(dm_pos)+list(stars_pos))
        vel=np.array(list(dm_vel)+list(stars_vel))
        mass=np.array(list(dm_mass)+list(stars_mass))
    
    #get the index of first stellar particles
    star_index=dm_count+gas_count
    print("data loaded")

    
    #-----------define softening length [kpc]-----------
    eps = gsoft(z)*np.ones(len(mass))
    
    #-----------Region where to compute the-----------
    #-----------angular momentum to align the galaxy-----------
    size_ang = RmaxoRhalf*hmr
    
    #-----------Rotate the galaxy in order to align its angular momentum with the z-axis-----------
    disk_total_j_region = np.sum(np.cross(stars_pos, stars_vel * stars_mass[:, np.newaxis])[np.where(np.sqrt(np.sum(stars_pos**2,axis=1))<=size_ang)], axis=0)/np.sum(stars_mass[np.where(np.sqrt(np.sum(stars_pos**2,axis=1))<=size_ang)])
    z_axis = disk_total_j_region / np.linalg.norm(disk_total_j_region)
    pos=align_coordinates_with_angular_momentum(pos, z_axis)
    print("galaxy rotated")
    
    #-----------calculate potential and kinematic energy-----------
    Phi_all, Phi0, kdtree = get_phi(pos,mass,eps)
    ke = np.sum(vel**2,axis=1)/2
    te = ke + Phi_all
    TUratio_s=2*np.sum(ke)/np.sum(Phi_all)
    print(TUratio_s)
    print("phi,T calculated")

    
    #-----------calculate potential energy, circular velocity and angular momentum in midplane-----------
    r=np.sqrt(np.sum(stars_pos**2,axis=1))
    #binning start from 0.99*minimal radius to 1.01*maximal radius
    M_r = 1.01*np.max(r)
    m_r = 0.99*np.min(r[r>0])
    pbins = np.logspace(np.log10(m_r), np.log10(M_r), 100, endpoint=True)
    rxy_target=0.5 * (pbins[:-1] + pbins[1:])
    #calculate circular velocity and potential in the mid-plane
    mid_vels,mid_pots= get_midplane_pot_vc(rxy_target,pos,mass,eps,kdtree)
    mid_pots=mid_pots-Phi0
    #calculate maximal angular momentum in these position
    j_circ=rxy_target*mid_vels
    #calculate binding energy in these position
    E_circ=0.5 * (mid_vels ** 2) + mid_pots
    
    #obtain interpolation function jc(E)
    j_from_E = interp1d(np.log10(-E_circ)[::-1], np.log10(j_circ)[::-1], fill_value='extrapolate', bounds_error=False)
    j_circ_star = 10**j_from_E(np.log10(-te[star_index:]))
    #Force nearly unbound particles into the spheroid either by setting their circular angular momentum to infinity
    j_circ_star[np.where(te[star_index:] > E_circ.max())] = np.inf
    #Handle those few particles with E<min(E_circ) for numerical fluctuations
    j_circ_star[np.where(te[star_index:] < E_circ.min())] = j_circ[0]
    print("jc calculated")

    #-----------calculate jzojc, jpojc, eb for stars-----------
    j_star = np.cross(stars_pos, stars_vel)
    jz_star = np.dot(j_star,z_axis)
    jz_by_jcirc_star = jz_star / j_circ_star
    jp_by_jcirc_star = (np.sqrt(np.sum(j_star**2,axis=1)-jz_star**2)) / j_circ_star
    eb_star=(te/(np.abs(te).max()))[star_index:]
    temax=np.abs(te).max()
    print("kinematics calculated")


    #-----------calculate age and metallicity for stars-----------
    birth_a=stellar_particles["StellarFormationTime"]
    birth_z=1/birth_a-1
    #CDMcosmo=FlatLambdaCDM(H0=100*cons.h, Om0=cons.Om0)
    #universe_age=CDMcosmo.age(cons.z).to_value()
    #age=universe_age-CDMcosmo.age(birth_z).to_value()
    #FeoH_sun=np.log10(55.845/1.0079) + (7.5 - 12)
    #FeoH=np.log10(stellar_particles["Metals"].T[8]/stellar_particles["Metals"].T[0])-FeoH_sun
    #Z=stellar_particles["Metallicity"]/0.0127
    print("archeology calculated")
    
    
    #-----------select stars-----------
    #exclued unbound, unresolved, wind, and too far away stellar particles
    if "StellarFormationTime" in stellar_particles.keys():
        skill=np.where((r<=RmaxoRhalf*hmr)&(r>eps[0])&(stellar_particles["StellarFormationTime"]>0)&
                (np.abs(jz_by_jcirc_star)<=1.5)&(eb_star<=0)&(jp_by_jcirc_star<=1.5))
    else:
        skill=np.where((r<=RmaxoRhalf*hmr)&(r>eps[0])&(np.abs(jz_by_jcirc_star)<=1.5)&(eb_star<=0)&(jp_by_jcirc_star<=1.5))
    jzojc_s=jz_by_jcirc_star[skill]
    jpojc_s=jp_by_jcirc_star[skill]
    eb_s=eb_star[skill]
    pos_s=stars_pos[skill]
    vel_s=stars_vel[skill]
    mass_s=stars_mass[skill]
    decom_mask[skill]=-1
    #age_s=age[skill]
    #Z_s=Z[skill]
    #FeoH_s=FeoH[skill]
    print("stellar particles selected ")


    #bincenter=np.linspace(1.01*np.sqrt(np.sum(pos_s**2,axis=1)).min(),0.99*np.sqrt(np.sum(pos_s**2,axis=1)).max(),25)
    #bin_halfwidth=2.5*(bincenter[1]-bincenter[0])
    #bin_left=bincenter-bin_halfwidth
    #bin_right=bincenter+bin_halfwidth

    #density=[]
    #for rr in range(len(bincenter)):
    #    delta_mass=M(pos, mass, bin_right[rr])-M(pos, mass, bin_left[rr])
    #    density.append(delta_mass/ 4 / np.pi / (bincenter[rr]) ** 2 / (bin_right[rr] - bin_left[rr]))
    #profile=np.array([density,bincenter])




    print("all done")
    
   
    #return jzojc_s, jpojc_s, eb_s, pos_s, vel_s, mass_s,decom_mask,TUratio_s,age_s, Z_s,FeoH_s, profile
    return jzojc_s, jpojc_s, eb_s, pos_s, vel_s, mass_s,decom_mask,TUratio_s



def get_phi(pos,mass,eps,theta=0.5):
    """
    Calculate gravitational potential given all considered particles
    
    Parameters
    ----------
    pos : array_like
        array of shape (N,3) storing the position of 
        the selected particles [kpc]
    mass : array_like
        array of shape (N,) storing the mass of 
        the selected particles [Msun]
    eps : array_like
        array of shape (N,) storing the softening length of 
        the selected particles [kpc]
    theta : float
        opening angle in the tree (default value: 0.5)
    Returns
    ----------
    kdtree : object
        tree for calculating gravity
    Phi_all : array_like
        array of shape (N,) storing the gravitational potential of 
        the selected particles [kpc^2 Gyr^-2]
    Phi0 : float
        the gravitational potential of the farthest particle, i.e. the minimum
    """
    G=cons.G
    

    kdtree=ConstructTree(pos, mass, softening=eps)
    Phi_all=PotentialTarget(pos, pos, mass,softening_target=eps,softening_source=eps, G=G, theta=theta, tree=kdtree,parallel=True, method='tree')
    Phi0=Phi_all[np.where(np.sum(pos**2,axis=1)==np.sum(pos**2,axis=1).max())][0]
    Phi_all=Phi_all-Phi0
    
    return Phi_all, Phi0, kdtree
    




def get_midplane_pot_vc(rxy_target,pos,mass,eps,kdtree):
    """
    Calculate gravitational potential and circular velocity for mid-plane
    
    Parameters
    ----------
    rxy_target : array_like
        array of shape (N,) storing the radial position for sampling [kpc]
    pos : array_like
        array of shape (N,3) storing the position of 
        the selected particles [kpc]
    mass : array_like
        array of shape (N,) storing the mass of 
        the selected particles [Msun]
    eps : array_like
        array of shape (N,) storing the softening length of 
        the selected particles [kpc]
    kdtree : object
        tree for calculating gravity
        
    Returns
    ----------
    vels : array_like
        array of shape (N,) storing the circular velocity of 
        mid-plane [kpc/Gyr]
    pots : array_like
        array of shape (N,) storing the gravitational potential of 
        mid-plane [kpc^2 Gyr^-2]
    """
    G=cons.G
    #Assuming axisymmtry and calulate potential and velocity by averaging
    #four points with equal sampling distance in the mid-plane 
    rs = np.array([position for r in rxy_target for position in [(r, 0, 0), (0, r, 0), (-r, 0, 0), (0, -r, 0)]], dtype=float)
    potential=PotentialTarget(rs, pos, mass,softening_target=eps[0]*np.ones(len(rs)),softening_source=eps, G=G, theta=0.5, tree=kdtree,parallel=True, method='tree')
    accel = AccelTarget(rs, pos, mass,softening_target=eps[0]*np.ones(len(rs)),softening_source=eps, G=G, theta=0.5, tree=kdtree,parallel=True, method='tree')

    pots = []

    i = 0

    for r in rxy_target:
        # Do four samples
        pot = []
        for pos in [(r, 0, 0), (0, r, 0), (-r, 0, 0), (0, -r, 0)]:
            pot.append(potential[i])
            i = i + 1
        #averaging
        pots.append(np.mean(pot))



    vels = []

    i = 0
    for r in rxy_target:
        r_acc_r = []
        for pos in [(r, 0, 0), (0, r, 0), (-r, 0, 0), (0, -r, 0)]:
            r_acc_r.append(np.dot(-accel[i, :], pos))
            i = i + 1

        vel2 = np.mean(r_acc_r)
        if vel2 > 0:
            vel = vel2**0.5
        else:
            vel = 0
        #averaging
        vels.append(vel)
    
    return np.array(vels), np.array(pots)



#------Step 1: bar------
#A star is a bar star if its orbit
#    (1) stays inside corotation,
#    (2) stays aligned with the bar,
#    (3) is elongated along the bar.
#Sub-steps:
#    (1.1) find the bar (m=2 Fourier amplitude and phase)       -> find_bar
#    (1.2) measure the pattern speed from the snapshot           -> pattern_speed
#    (1.3) tabulate the potential and the force on a grid        -> field_grid
#    (1.4) find corotation
#    (1.5) keep stars that are bound inside corotation (Jacobi energy)
#    (1.6) follow the orbit of each kept star in the rotating potential
#    (1.7) measure alignment A, elongation Q and largest radius Rmax on the orbit
#    (1.8) bar star:  A > 0.5,  Q > 0.5,  Rmax < R_corotation
#The gravity comes from the same pytreegrav tree as in get_kinematics
#(ConstructTree, PotentialTarget, AccelTarget, get_midplane_pot_vc), with the
#same softening, G and opening angle.

#(1.1) and (1.2): bar and pattern speed
def find_bar(R, phi, z, mass, hmr, eps, A2_min=0.2, dphi_max=10.0, zmax=3.0):
    """
    Find the bar from the m=2 Fourier amplitude and phase of the stars

    A bar is the highest A2 peak (>= A2_min) whose phase is constant, within
    dphi_max, from the peak down to the centre.

    Parameters
    ----------
    R, phi, z : array_like
        arrays of shape (N,) storing the cylindrical coordinates of the
        stellar particles in the disc frame [kpc, rad, kpc]
    mass : array_like
        array of shape (N,) storing the stellar masses [Msun]
    hmr : float
        half-stellar-mass radius [kpc]
    eps : float
        softening length [kpc]
    A2_min : float
        minimal peak amplitude of a bar (default value: 0.2)
    dphi_max : float
        tolerance on the phase [deg] (default value: 10)
    zmax : float
        only stars with |z| < zmax are used [kpc] (default value: 3)

    Returns
    ----------
    bar : dict_like
        "has_bar" -- True if a bar is found
        "A2max"   -- maximal m=2 amplitude
        "Rbar"    -- bar radius [kpc]
        "phi_bar" -- bar angle in the disc frame [rad]
    """
    dphi_max = np.deg2rad(dphi_max)
    wrap = lambda a: (a + np.pi / 2) % np.pi - np.pi / 2

    #radial bins
    Rmax = min(4.0 * hmr, 25.0)
    nbin = int(np.clip(Rmax / max(eps, 0.15), 20, 80))
    edges = np.linspace(0, Rmax, nbin + 1)
    Rc = 0.5 * (edges[1:] + edges[:-1])
    dR = Rc[1] - Rc[0]

    #m=2 amplitude and phase in each bin
    thin = np.abs(z) < zmax
    ib = np.digitize(R[thin], edges) - 1
    ok = (ib >= 0) & (ib < nbin)
    ib = ib[ok]
    w = mass[thin][ok]
    ph = phi[thin][ok]
    c = np.bincount(ib, weights=w * np.cos(2 * ph), minlength=nbin)
    s = np.bincount(ib, weights=w * np.sin(2 * ph), minlength=nbin)
    wt = np.bincount(ib, weights=w, minlength=nbin)
    n = np.bincount(ib, minlength=nbin)
    with np.errstate(invalid="ignore", divide="ignore"):
        A2 = np.hypot(c, s) / wt
        ph2 = 0.5 * np.arctan2(s, c)
    good = (n > 100) & (Rc > eps)

    bar = dict(has_bar=False, A2max=np.nan, Rbar=0.0, phi_bar=np.nan)
    if good.sum() < 5:
        return bar
    bar["A2max"] = float(np.nanmax(np.where(good, A2, np.nan)))

    #try the five highest peaks
    for ipk in np.argsort(np.where(good, -A2, np.inf))[:5]:
        if not good[ipk] or A2[ipk] < A2_min:
            break
        #outwards: same phase and A2 above a quarter of the peak
        j = ipk
        while (j + 1 < nbin and good[j + 1] and abs(wrap(ph2[j + 1] - ph2[ipk])) < dphi_max
               and A2[j + 1] > max(0.25 * A2[ipk], 0.1)):
            j += 1
        #inwards: same phase
        i = ipk
        while i - 1 >= 0 and good[i - 1] and abs(wrap(ph2[i - 1] - ph2[ipk])) < dphi_max:
            i -= 1
        Rbar = Rc[j] + 0.5 * dR
        Rin = Rc[i] - 0.5 * dR
        #the constant phase must reach the centre
        if Rin <= max(3 * eps, 0.15 * Rbar) and (j - i) >= 3:
            inside = thin & (R < Rbar)
            phi_bar = 0.5 * np.angle(np.sum(mass[inside] * np.exp(2j * phi[inside])))
            bar.update(has_bar=True, A2max=float(A2[ipk]), Rbar=float(Rbar), phi_bar=float(phi_bar))
            return bar
    return bar


def pattern_speed(R, phi, vR, vphi, mass, R0, R1):
    """
    Pattern speed of the bar from one snapshot (Dehnen, Semczuk & Schoenrich 2023)

    C = sum m W(R) exp(2i phi) is the m=2 pattern of the bar region, and its
    time derivative follows from the velocities of the stars:
        Omega_p = 0.5 * Im( dC/dt / C )

    Parameters
    ----------
    R, phi : array_like
        arrays of shape (N,) storing the cylindrical coordinates [kpc, rad]
    vR, vphi : array_like
        arrays of shape (N,) storing the radial and azimuthal velocities [kpc/Gyr]
    mass : array_like
        array of shape (N,) storing the stellar masses [Msun]
    R0, R1 : float
        the window W(R) covers R0 < R < R1 [kpc]

    Returns
    ----------
    Omega_p : float
        pattern speed [rad/Gyr]
    """
    x = (R - R0) / (R1 - R0)
    use = (x > 0) & (x < 1)
    x = x[use]
    W = 16 * x**2 * (1 - x)**2
    dW = 16 * (2 * x * (1 - x)**2 - 2 * x**2 * (1 - x)) / (R1 - R0)
    e = np.exp(2j * phi[use])
    C = np.sum(mass[use] * W * e)
    dC = np.sum(mass[use] * (dW * vR[use] + 2j * W * vphi[use] / R[use]) * e)
    return 0.5 * np.imag(dC / C)


#(1.3): potential and force on a grid
def field_grid(pos, mass, eps, kdtree, box, n_grid=64):
    """
    Tabulate the force and the potential of all particles on a grid

    The grid covers 0 <= x, y, z <= box and is finer near the centre:
        x_i = scale * sinh(i * du),  i = 0 ... n_grid-1
    Each node is evaluated at its 8 mirror images and averaged, so the field
    is symmetric about the three principal planes of the bar.

    Parameters
    ----------
    pos : array_like
        array of shape (N,3) storing the position of all particles
        in the bar frame [kpc]
    mass : array_like
        array of shape (N,) storing the mass of all particles [Msun]
    eps : array_like
        array of shape (N,) storing the softening length [kpc]
    kdtree : object
        tree for calculating gravity
    box : float
        half-size of the region covered by the grid [kpc]
    n_grid : int
        number of nodes along each axis (default value: 64)

    Returns
    ----------
    table : array_like
        array of shape (n_grid,n_grid,n_grid,4) storing a_x, a_y, a_z
        [kpc Gyr^-2] and the potential [kpc^2 Gyr^-2] at the nodes
    scale, du : float
        parameters of the grid
    """
    G = cons.G
    scale = box / 25.0
    du = np.arcsinh(box / scale) / (n_grid - 1)
    g = scale * np.sinh(du * np.arange(n_grid))
    nodes = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    soft = eps[0] * np.ones(len(nodes))

    table = np.zeros((len(nodes), 4))
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                sign = np.array([sx, sy, sz])
                target = nodes * sign
                acc = AccelTarget(target, pos, mass, softening_target=soft, softening_source=eps,
                                  G=G, theta=0.5, tree=kdtree, parallel=True, method='tree')
                phi = PotentialTarget(target, pos, mass, softening_target=soft, softening_source=eps,
                                      G=G, theta=0.5, tree=kdtree, parallel=True, method='tree')
                table[:, :3] += acc * sign / 8.0
                table[:, 3] += phi / 8.0
    return table.reshape(n_grid, n_grid, n_grid, 4), scale, du


@njit(cache=True)
def _field(table, scale, du, x, y, z):
    """
    Force and potential at one point by linear interpolation in the grid

    Returns (inside, a_x, a_y, a_z, phi); inside is False beyond the grid.
    """
    n = table.shape[0]
    ux = math.asinh(abs(x) / scale) / du
    uy = math.asinh(abs(y) / scale) / du
    uz = math.asinh(abs(z) / scale) / du
    i = int(ux)
    j = int(uy)
    k = int(uz)
    if i >= n - 1 or j >= n - 1 or k >= n - 1:
        return False, 0.0, 0.0, 0.0, 0.0
    fx = ux - i
    fy = uy - j
    fz = uz - k
    ax = 0.0
    ay = 0.0
    az = 0.0
    phi = 0.0
    for di in range(2):
        wx = fx if di == 1 else 1.0 - fx
        for dj in range(2):
            wy = fy if dj == 1 else 1.0 - fy
            for dk in range(2):
                w = wx * wy * (fz if dk == 1 else 1.0 - fz)
                ax += w * table[i + di, j + dj, k + dk, 0]
                ay += w * table[i + di, j + dj, k + dk, 1]
                az += w * table[i + di, j + dj, k + dk, 2]
                phi += w * table[i + di, j + dj, k + dk, 3]
    #mirror symmetry
    if x < 0:
        ax = -ax
    if y < 0:
        ay = -ay
    if z < 0:
        az = -az
    return True, ax, ay, az, phi


@njit(parallel=True, cache=True)
def grid_potential(table, scale, du, pos):
    """
    Potential at the positions pos (N,3) from the grid [kpc^2 Gyr^-2]
    (nan beyond the grid)
    """
    N = len(pos)
    phi = np.empty(N)
    for i in prange(N):
        inside, ax, ay, az, p = _field(table, scale, du, pos[i, 0], pos[i, 1], pos[i, 2])
        phi[i] = p if inside else np.nan
    return phi


#(1.6) and (1.7): orbits
@njit(parallel=True, cache=True)
def radial_period(R, vR, vphi, lnR_grid, pot_grid, nquad=48):
    """
    Radial period of the planar orbit of each star in the azimuthally
    averaged mid-plane potential

    T_r = 2 * integral from pericentre to apocentre of dR / v_R, with
    v_R^2 = 2 [E - Phi(R)] - L^2 / R^2

    Parameters
    ----------
    R, vR, vphi : array_like
        arrays of shape (N,) storing the radius [kpc] and the radial and
        azimuthal velocities [kpc/Gyr]
    lnR_grid, pot_grid : array_like
        arrays of shape (M,) storing ln(R) (equally spaced) and the
        mid-plane potential [kpc^2 Gyr^-2]

    Returns
    ----------
    Tr : array_like
        array of shape (N,) storing the radial period [Gyr]
    """
    N = len(R)
    M = len(lnR_grid)
    u0 = lnR_grid[0]
    h = lnR_grid[1] - lnR_grid[0]
    Rg = np.exp(lnR_grid)
    Tr = np.empty(N)
    for i in prange(N):
        Ri = min(max(R[i], Rg[0]), Rg[M - 1])
        t = (math.log(Ri) - u0) / h
        j = min(int(t), M - 2)
        pot_i = pot_grid[j] + (t - j) * (pot_grid[j + 1] - pot_grid[j])
        E = 0.5 * (vR[i]**2 + vphi[i]**2) + pot_i
        L2 = (R[i] * vphi[i])**2

        #apocentre: first grid point outside R where v_R^2 < 0
        j0 = min(max(j + 1, 1), M - 1)
        Ra = Rg[M - 1]
        for q in range(j0, M):
            f1 = 2.0 * (E - pot_grid[q]) - L2 / Rg[q]**2
            if f1 < 0:
                f0 = 2.0 * (E - pot_grid[q - 1]) - L2 / Rg[q - 1]**2
                w = f0 / (f0 - f1) if f0 > 0 else 1.0
                Ra = math.exp(lnR_grid[q - 1] + w * h)
                break
        Ra = max(Ra, R[i])

        #pericentre: last grid point inside R where v_R^2 < 0
        Rp = Rg[0]
        for q in range(j0 - 1, -1, -1):
            f0 = 2.0 * (E - pot_grid[q]) - L2 / Rg[q]**2
            if f0 < 0:
                f1 = 2.0 * (E - pot_grid[q + 1]) - L2 / Rg[q + 1]**2
                w = -f0 / (f1 - f0) if f1 > 0 else 0.0
                Rp = math.exp(lnR_grid[q] + w * h)
                break
        Rp = min(Rp, R[i])

        #quadrature with R = Rm - dR cos(eta), which removes the end-point singularities
        Rm = 0.5 * (Ra + Rp)
        dR = max(0.5 * (Ra - Rp), 1e-12)
        T = 0.0
        de_ = math.pi / nquad
        for q in range(nquad):
            eta = (q + 0.5) * de_
            Rq = Rm - dR * math.cos(eta)
            Rc = min(max(Rq, Rg[0]), Rg[M - 1])
            t = (math.log(Rc) - u0) / h
            j = min(int(t), M - 2)
            pot_q = pot_grid[j] + (t - j) * (pot_grid[j + 1] - pot_grid[j])
            vr2 = max(2.0 * (E - pot_q) - L2 / Rq**2, 1e-12 * (abs(E) + 1e-30))
            T += dR * math.sin(eta) / math.sqrt(vr2) * de_
        Tr[i] = 2.0 * T
    return Tr


@njit(parallel=True, cache=True)
def follow_orbits(pos, vel, Tr, Omega_p, table, scale, du, n_periods=40, n_steps=256, n_samples=32):
    """
    Follow each star in the frozen potential rotating at Omega_p and measure
    the alignment, the elongation and the largest radius of its orbit

    Leapfrog (kick-drift-kick) in the non-rotating frame; the force is taken
    from the grid after rotating the position into the frame of the bar.
    Each star has its own time step, Tr / n_steps.

    Parameters
    ----------
    pos, vel : array_like
        arrays of shape (N,3) storing position [kpc] and velocity [kpc/Gyr]
        in the bar frame at the time of the snapshot (velocities are those
        in the non-rotating frame)
    Tr : array_like
        array of shape (N,) storing the radial period of each star [Gyr]
    Omega_p : float
        pattern speed [rad/Gyr]
    table, scale, du :
        the grid of field_grid
    n_periods : int
        number of radial periods to follow (default value: 40)
    n_steps : int
        time steps per radial period (default value: 256)
    n_samples : int
        points per radial period at which the orbit is examined (default value: 32)

    Returns
    ----------
    n_apo : array_like
        array of shape (N,) storing the number of apocentres found
    A : array_like
        array of shape (N,) storing the alignment, the mean of cos(2 phi)
        at the apocentres, with phi measured from the bar
    Q : array_like
        array of shape (N,) storing the elongation
        (<x^2> - <y^2>) / (<x^2> + <y^2>)
    Rmax : array_like
        array of shape (N,) storing the largest cylindrical radius reached
        [kpc] (inf if the star leaves the grid)
    """
    N = len(Tr)
    n_apo = np.zeros(N)
    A = np.full(N, np.nan)
    Q = np.full(N, np.nan)
    Rmax = np.full(N, np.inf)
    every = n_steps // n_samples
    for i in prange(N):
        dt = Tr[i] / n_steps
        x = pos[i, 0]
        y = pos[i, 1]
        z = pos[i, 2]
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]
        inside, ax, ay, az, p = _field(table, scale, du, x, y, z)
        if not inside:
            continue

        #first sample: the snapshot itself
        R2 = x * x + y * y
        sum_x2 = x * x
        sum_y2 = y * y
        R2max = R2
        R2_before = -1.0
        R2_last = R2
        c2_last = (x * x - y * y) / max(R2, 1e-30)
        napo = 0
        sum_c2 = 0.0
        escaped = False

        for step in range(1, n_periods * n_steps + 1):
            #kick, drift
            vx += 0.5 * dt * ax
            vy += 0.5 * dt * ay
            vz += 0.5 * dt * az
            x += dt * vx
            y += dt * vy
            z += dt * vz
            #force in the bar frame, which has turned by Omega_p * t
            angle = Omega_p * dt * step
            c = math.cos(angle)
            s = math.sin(angle)
            xb = c * x + s * y
            yb = -s * x + c * y
            inside, axb, ayb, az, p = _field(table, scale, du, xb, yb, z)
            if not inside:
                escaped = True
                break
            ax = c * axb - s * ayb
            ay = s * axb + c * ayb
            #kick
            vx += 0.5 * dt * ax
            vy += 0.5 * dt * ay
            vz += 0.5 * dt * az

            if step % every == 0:
                R2 = xb * xb + yb * yb
                sum_x2 += xb * xb
                sum_y2 += yb * yb
                if R2 > R2max:
                    R2max = R2
                #the previous sample is an apocentre if it is a maximum of R
                if R2_before >= 0.0 and R2_last > R2_before and R2_last >= R2:
                    napo += 1
                    sum_c2 += c2_last
                R2_before = R2_last
                R2_last = R2
                c2_last = (xb * xb - yb * yb) / max(R2, 1e-30)

        if escaped:
            continue
        n_apo[i] = napo
        if napo > 0:
            A[i] = sum_c2 / napo
        Q[i] = (sum_x2 - sum_y2) / (sum_x2 + sum_y2)
        Rmax[i] = math.sqrt(R2max)
    return n_apo, A, Q, Rmax


#main function of the bar step
def select_bar(subhalo_data, particle_data, decom_mask=None, RmaxoRhalf=5,
               A2_min=0.2, A_min=0.5, Q_min=0.5, n_periods=40, n_steps=256, n_grid=64):
    """
    Select the bar stars of a galaxy by their orbits

    Parameters
    ----------
    subhalo_data, particle_data : dict_like
        the same dictionaries as for get_kinematics
    decom_mask : array_like
        array of shape (N_star,) returned by get_kinematics; only the stars
        it selected (decom_mask != -99) are considered. If None, all stars
        with eps < r < RmaxoRhalf * hmr are considered
    RmaxoRhalf : float
        region used to align the galaxy, scaled by the half-stellar-mass
        radius, as in get_kinematics (default value: 5)
    A2_min : float
        minimal m=2 amplitude of a bar (default value: 0.2)
    A_min : float
        minimal alignment of a bar orbit (default value: 0.5)
    Q_min : float
        minimal elongation of a bar orbit (default value: 0.5)
    n_periods : int
        number of radial periods each orbit is followed (default value: 40)
    n_steps : int
        time steps per radial period (default value: 256)
    n_grid : int
        nodes per axis of the force grid (default value: 64)

    Returns
    ----------
    bar_mask : array_like
        boolean array of shape (N_star,), in the order of the stellar
        particles (the same as decom_mask); True for bar stars
    info : dict_like
        "has_bar", "A2max", "Rbar" [kpc], "phi_bar" [rad] -- the bar
        "Omega_p" -- pattern speed [rad/Gyr] (1 km/s/kpc = 1.0227 rad/Gyr)
        "Rcr"     -- corotation radius [kpc]
        "Phi_L"   -- effective potential at the Lagrange point [kpc^2 Gyr^-2]
        "z_axis"  -- rotation axis of the stars (unit vector)
        "index"   -- indices (into the stellar particles) of the stars
                     inside corotation
        "EJ", "A", "Q", "Rmax", "n_apo" -- arrays for these stars: Jacobi
                     energy, alignment, elongation, largest radius, number
                     of apocentres (nan for stars that were not followed)
    """
    z = cons.z
    G = cons.G

    #-----------load data (as in get_kinematics)-----------
    galaxy_center_coord = subhalo_data["SubhaloPos"]
    galaxy_center_vel = subhalo_data["SubhaloVel"]
    hmr = subhalo_data["SubhaloHMR"]
    gas_count = subhalo_data["SubhaloLenType"][0]

    stellar_particles = particle_data["PartType4"]
    dm_particles = particle_data["PartType1"]
    gas_particles = particle_data["PartType0"]

    stars_pos = format_particles(stellar_particles["Coordinates"], galaxy_center_coord)
    stars_vel = stellar_particles["Velocities"] - galaxy_center_vel
    stars_mass = stellar_particles["Masses"]
    dm_pos = format_particles(dm_particles["Coordinates"], galaxy_center_coord)
    dm_mass = dm_particles["Masses"]
    if gas_count != 0:
        gas_pos = format_particles(gas_particles["Coordinates"], galaxy_center_coord)
        pos = np.vstack((dm_pos, gas_pos, stars_pos))
        mass = np.concatenate((dm_mass, gas_particles["Masses"], stars_mass))
    else:
        pos = np.vstack((dm_pos, stars_pos))
        mass = np.concatenate((dm_mass, stars_mass))
    eps = gsoft(z) * np.ones(len(mass))
    bar_mask = np.zeros(len(stars_mass), dtype=bool)

    #-----------rotate the galaxy: z along the angular momentum of the stars-----------
    r = np.sqrt(np.sum(stars_pos**2, axis=1))
    near = r <= RmaxoRhalf * hmr
    j_tot = np.sum(np.cross(stars_pos, stars_vel * stars_mass[:, np.newaxis])[near], axis=0)
    z_axis = j_tot / np.linalg.norm(j_tot)
    stars_pos = align_coordinates_with_angular_momentum(stars_pos, z_axis)
    stars_vel = align_coordinates_with_angular_momentum(stars_vel, z_axis)
    pos = align_coordinates_with_angular_momentum(pos, z_axis)

    #-----------stars to consider-----------
    if decom_mask is not None:
        chosen = np.where(np.asarray(decom_mask) != -99)[0]
    elif "StellarFormationTime" in stellar_particles.keys():
        chosen = np.where(near & (r > eps[0]) & (stellar_particles["StellarFormationTime"] > 0))[0]
    else:
        chosen = np.where(near & (r > eps[0]))[0]
    P = stars_pos[chosen]
    V = stars_vel[chosen]
    m = stars_mass[chosen]

    #-----------(1.1): find the bar-----------
    R = np.hypot(P[:, 0], P[:, 1])
    phi = np.arctan2(P[:, 1], P[:, 0])
    info = find_bar(R, phi, P[:, 2], m, hmr, eps[0], A2_min=A2_min)
    info["z_axis"] = z_axis
    if not info["has_bar"]:
        print("no bar found (maximal A2 = %.2f)" % info["A2max"])
        return bar_mask, info
    Rbar = info["Rbar"]
    phi_bar = info["phi_bar"]
    print("bar found: A2 = %.2f, Rbar = %.2f kpc" % (info["A2max"], Rbar))

    #-----------(1.2): pattern speed-----------
    vR = (P[:, 0] * V[:, 0] + P[:, 1] * V[:, 1]) / R
    vphi = (P[:, 0] * V[:, 1] - P[:, 1] * V[:, 0]) / R
    Omega_p = pattern_speed(R, phi, vR, vphi, m, 0.2 * Rbar, Rbar)
    info["Omega_p"] = float(Omega_p)
    print("pattern speed: %.2f rad/Gyr = %.2f km/s/kpc" % (Omega_p, Omega_p / 1.0227))

    #-----------rotate about z so that the bar lies along x-----------
    c = np.cos(phi_bar)
    s = np.sin(phi_bar)
    turn = lambda a: np.column_stack((c * a[:, 0] + s * a[:, 1], -s * a[:, 0] + c * a[:, 1], a[:, 2]))
    P = turn(P)
    V = turn(V)
    pos = turn(pos)

    #-----------(1.4): corotation, where Omega_c(R) = Omega_p-----------
    #(done before the grid of (1.3), because it fixes the size of the grid)
    kdtree = ConstructTree(pos, mass, softening=eps)
    r_grid = np.logspace(np.log10(0.03), np.log10(max(100.0, 4 * Rbar)), 150)
    mid_vels, mid_pots = get_midplane_pot_vc(r_grid, pos, mass, eps, kdtree)
    Omega_c = mid_vels / r_grid
    below = np.where((r_grid > 0.3) & (Omega_c < Omega_p))[0]
    if len(below) == 0 or below[0] == 0:
        print("no corotation found")
        info["has_bar"] = False
        return bar_mask, info
    k = below[0]
    Rcr = r_grid[k - 1] + (Omega_c[k - 1] - Omega_p) / (Omega_c[k - 1] - Omega_c[k]) * (r_grid[k] - r_grid[k - 1])
    info["Rcr"] = float(Rcr)
    print("corotation: %.2f kpc = %.2f Rbar" % (Rcr, Rcr / Rbar))

    #-----------(1.3): force and potential on a grid-----------
    box = 1.25 * Rcr
    table, scale, du = field_grid(pos, mass, eps, kdtree, box, n_grid=n_grid)
    print("force grid calculated")

    #-----------(1.5): stars bound inside corotation-----------
    #effective potential at the Lagrange point on the bar axis
    xs = np.linspace(0.05, 2.5 * Rcr, 1000)
    axis = np.column_stack((np.concatenate((xs, -xs)), np.zeros(2 * len(xs)), np.zeros(2 * len(xs))))
    phi_axis = PotentialTarget(axis, pos, mass, softening_target=eps[0] * np.ones(len(axis)), softening_source=eps,
                               G=G, theta=0.5, tree=kdtree, parallel=True, method='tree')
    phi_axis = 0.5 * (phi_axis[:len(xs)] + phi_axis[len(xs):])
    Phi_L = np.max(phi_axis - 0.5 * Omega_p**2 * xs**2)
    info["Phi_L"] = float(Phi_L)

    #Jacobi energy of the stars inside corotation
    R = np.hypot(P[:, 0], P[:, 1])
    cand = np.where(R < Rcr)[0]
    Pc = np.ascontiguousarray(P[cand])
    Vc = np.ascontiguousarray(V[cand])
    EJ = (0.5 * np.sum(Vc**2, axis=1) + grid_potential(table, scale, du, Pc)
          - Omega_p * (Pc[:, 0] * Vc[:, 1] - Pc[:, 1] * Vc[:, 0]))
    bound = EJ < Phi_L          #False where EJ is nan (outside the grid)
    print("%d stars inside corotation, %d of them bound" % (len(cand), bound.sum()))

    #-----------(1.6) and (1.7): follow the bound stars-----------
    lnR = np.linspace(np.log(r_grid[0]), np.log(r_grid[-1]), 800)
    pot_fine = CubicSpline(np.log(r_grid), mid_pots)(lnR)
    Rc_ = R[cand][bound]
    vRc = (Pc[bound, 0] * Vc[bound, 0] + Pc[bound, 1] * Vc[bound, 1]) / Rc_
    vphic = (Pc[bound, 0] * Vc[bound, 1] - Pc[bound, 1] * Vc[bound, 0]) / Rc_
    Tr = np.clip(radial_period(Rc_, vRc, vphic, lnR, pot_fine), 1e-3, 5.0)
    n_apo, A, Q, Rmax = follow_orbits(Pc[bound], Vc[bound], Tr, Omega_p, table, scale, du,
                                      n_periods=n_periods, n_steps=n_steps)
    print("orbits followed")

    #-----------(1.8): decide-----------
    is_bar = (n_apo >= 3) & (A > A_min) & (Q > Q_min) & (Rmax < Rcr)
    bar_mask[chosen[cand[bound][is_bar]]] = True
    print("bar: %.1f%% of the stellar mass considered" % (100 * stars_mass[bar_mask].sum() / m.sum()))

    info["index"] = chosen[cand]
    info["EJ"] = EJ
    for name, arr in (("A", A), ("Q", Q), ("Rmax", Rmax), ("n_apo", n_apo)):
        out = np.full(len(cand), np.nan)
        out[bound] = arr
        info[name] = out
    return bar_mask, info



#------Step 2: counter-rotating disc------
def find_counter_peak(jzojc,masses,lim=-0.3,dbin=0.01,min_part=100):
    """
    Look for a counter-rotating disc in the circularity distribution:
    a retrograde peak, the valley between this peak and the spheroid
    (centred on eps = 0), and the level of the valley

    Beyond the valley the spheroid follows a straight line, from the level L
    at the valley down to 0 at eps = -1:
        S(eps) = L * (1 + eps) / (1 + eps_valley)        (0 for eps < -1)
    What is above this line is the counter-rotating disc, so a star there
    is counter-rotating disc with probability
        p(eps) = 1 - S(eps) / N(eps)        (0 where N(eps) < S(eps))

    Parameters
    ----------
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of
        the selected particles (without the bar stars)
    masses : array_like
        array of shape (N,) storing the mass of these particles [Msun]
    lim : float
        the retrograde peak is looked for at eps < lim
        (default value: -0.3, the same range as for the mirror point of the bulge)
    dbin : float
        bin width of the circularity histogram
        (default value: 0.01, as in assign_label)
    min_part : int
        with fewer particles than this nothing is looked for
        (default value: 100, as for the discs in assign_label)

    Returns
    ----------
    out : dict_like
        "found"      -- True if there is a retrograde peak with a valley
        "eps_peak"   -- circularity of the retrograde peak
        "eps_valley" -- circularity of the valley
        "level"      -- height of the histogram at the valley [Msun per bin]
        "smooth"     -- smoothing width that was used
        "centres"    -- bin centres of the histogram
        "prob"       -- probability, in each bin, that a star is
                        counter-rotating disc (0 on the spheroid's side of
                        the valley)
        only "found" (False) is given if nothing is found
    """
    jzojc=np.asarray(jzojc,dtype=float)
    masses=np.asarray(masses,dtype=float)
    out=dict(found=False)

    if len(jzojc)<min_part:
        return out

    #smoothing width, the same as for the mirror point of the bulge
    smooth=smoothing_width(jzojc,masses)
    if not smooth>0:
        return out

    #mass-weighted histogram of circularity
    #get_kinematics keeps |eps|<=1.5
    edges=np.round(np.arange(-1.5,1.5+0.5*dbin,dbin),6)
    c=0.5*(edges[1:]+edges[:-1])
    hist=np.histogram(jzojc,bins=edges,weights=masses)[0].astype(float)

    #smoothed distribution and its slope
    #the smoothed curve is used only to find the peak and the valley
    hist_s=gaussian_filter1d(hist,smooth/dbin,mode="constant")
    d1=np.gradient(hist_s)

    #bin of the centre of the spheroid, eps = 0
    ic=int(np.clip(np.searchsorted(c,0.0),1,len(c)-1))

    #retrograde peaks: the slope goes from positive to negative, at eps < lim
    peaks=[i for i in range(1,ic) if d1[i-1]>0 and d1[i]<=0 and c[i]<lim and hist_s[i]>0]
    if len(peaks)==0:
        return out
    #the highest one
    ip=max(peaks,key=lambda i: hist_s[i])

    #valley: the lowest point between the peak and the centre
    iv=ip+int(np.argmin(hist_s[ip:ic+1]))
    if iv==ip:
        return out

    #level of the valley, from the unsmoothed histogram (mean of 5 bins)
    level=hist[max(iv-2,0):iv+3].mean()

    #beyond the valley the spheroid follows a straight line, from this level
    #at the valley down to 0 at eps = -1
    #(a valley at eps <= -1 leaves no room for the line: the level is kept)
    if c[iv]>-1:
        line=level*np.clip((1.0+c)/(1.0+c[iv]),0.0,1.0)
    else:
        line=np.full(len(c),level)

    #the stars above the line are the counter-rotating disc
    prob=np.where(hist>0,1.0-np.minimum(line,hist)/np.maximum(hist,1e-300),0.0)
    prob[iv:]=0.0

    out.update(found=True,eps_peak=float(c[ip]),eps_valley=float(c[iv]),level=float(level),
               smooth=smooth,centres=c,prob=prob)
    return out


def select_counter_disc(jzojc,masses,bar_mask=None,min_part=100):
    """
    Select the stars of the counter-rotating disc

    A counter-rotating disc is a second peak of the circularity distribution,
    on the retrograde side. It is taken out after the bar and before Ecut is
    found, from all the stars that are left at once.

    Parameters
    ----------
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of
        the selected particles
    masses : array_like
        array of shape (N,) storing the mass of
        the selected particles [Msun]
    bar_mask : array_like of bool or None
        array of shape (N,), True for bar stars (from select_bar, in the
        order of the selected particles). If None, no star is taken out
    min_part : int
        smallest number of particles of a counter-rotating disc
        (default value: 100, as for the discs in assign_label)

    Returns
    ----------
    counter_mask : array_like of bool
        array of shape (N,), True for the stars of the counter-rotating disc
    info : dict_like
        the output of find_counter_peak (peak, valley, level), and
        "f_counter" -- mass fraction of the counter-rotating disc
                       (of all the selected particles)
    """
    jzojc=np.asarray(jzojc,dtype=float)
    masses=np.asarray(masses,dtype=float)

    #bar stars are taken out; everything below is done without them
    if bar_mask is None:
        keep=np.ones(len(jzojc),dtype=bool)
    else:
        keep=~np.asarray(bar_mask,dtype=bool)
    keep=keep&np.isfinite(jzojc)

    counter_mask=np.zeros(len(jzojc),dtype=bool)

    #retrograde peak, valley and probability from the circularity distribution
    info=find_counter_peak(jzojc[keep],masses[keep],min_part=min_part)

    if info["found"]:
        ids=np.where(keep)[0]
        eps=jzojc[ids]
        #probability of each star, from the bins
        p=np.interp(eps,info["centres"],info["prob"])
        #The seed is fixed for reproducibility
        rng=np.random.default_rng(42)
        #[0;1)
        ra=rng.random(len(eps))
        counter_mask[ids[(eps<info["eps_valley"])&(ra<p)]]=True

        #Requiring at least 100 particles for the counter-rotating disc
        if counter_mask.sum()<min_part:
            counter_mask[:]=False

    info["f_counter"]=float(masses[counter_mask].sum()/masses.sum()) if len(masses)>0 else 0.0
    print('counter-rotating disc: %.1f%% of the stellar mass considered'%(100*info["f_counter"]))

    return counter_mask,info



#------Step 3: energy threshold------
def get_Ecut(eb,masses,nbins = 25,M_bin=400,m_bin=80,toll=1.5,shrink=2,Mmin = 0.05,Emin = -0.9):
    """
    Calculate energy threshold for subhalo using method from Zana et al. 2022
    
    Parameters
    ----------
    eb : array_like
        array of shape (N,) storing the scaled binding energy of 
        the selected particles
    masses : array_like
        array of shape (N,) storing the mass of 
        the selected particles [Msun]

        
    Returns
    ----------
    Ecut : float
        energy threshold found by algorithm
    """
    
    
    
    
    if len(eb)<100:
        print('Ecut = ', 0)
        return 0

    #Fix the number of bin as a function of Npart
    NbinMax = max(min(int(0.5*np.sqrt(len(eb))), M_bin), m_bin)


    #This is to exclude the outer tail of bound particles
    M_E = np.quantile(eb, 0.9)
    #m_E = np.min(eb)
    m_E = np.quantile(eb, 0.01)
    Ecut, E_val = FindMin(eb, m_E, M_E, nbins)


    #If no minimum is found or the only minimum is too close to -1 (Maybe a GC?)
    if len(Ecut)==0 or (len(Ecut)==1 and Ecut<Emin):


        M_E = np.max(eb)
        Ecut, E_val = FindMin(eb, m_E, M_E, nbins)
        Ecut = Ecut
    #If one or none minima are found
    if len(Ecut)<=1:
        D = (M_E-m_E)/float(nbins)
        #Avoid the following loop
        nbins = NbinMax+1
    else:
        D = (M_E-m_E)/float(nbins)
        lb = Ecut-(toll*D)
        rb = Ecut+(toll*D)

    #-------

    while nbins < NbinMax:
        nbins = shrink*nbins
        D = D/shrink
        pos_E_refined, val_refined = FindMin(eb, m_E, M_E, nbins)
        EcutTEMP = []
        E_valTEMP = []
        for i, v in enumerate(E_val):
            pTEMP = pos_E_refined[(pos_E_refined<=rb[i])*(pos_E_refined>=lb[i])]
            vTEMP = val_refined[(pos_E_refined<=rb[i])*(pos_E_refined>=lb[i])]
            if len(pTEMP)>0:
                #A rifened position and value for each original minimum is stored. 
                #The value of the minima is summed to the original ones to avoid strange local minima 
                EcutTEMP.append(pTEMP[np.argmin(vTEMP)])
                E_valTEMP.append(v+np.min(vTEMP))

        Ecut = np.array(EcutTEMP)
        E_val = np.array(E_valTEMP)



        if len(Ecut)<=1:
            break

        lb = Ecut-(toll*D)
        rb = Ecut+(toll*D)
   
    #-------
    
    #If no energy cut is found		
    if len(Ecut)==0:
        Ecut = 0
    else:
        #Try to avoid strange nuclear minima with low mass if there are better alternatives
        rel_filt = [bool((np.sum(masses[eb<E])/np.sum(masses)>=Mmin)+(E>=Emin)) for E in Ecut]
        if len(Ecut[rel_filt])==0:
            Ecut = Ecut[np.argmin(E_val)]
        else:
            Ecut = Ecut[rel_filt][np.argmin(E_val[rel_filt])]
        Ecut = RefineMin(eb, Ecut, D, (M_E-m_E)/NbinMax, shrink)

            
    print('Ecut = ', Ecut)
    print('nbins = ', nbins)
    

    
    return Ecut

def FindMin(q, m_E, M_E, nbins):

    """
    It looks for the minima in the distribution of energies q in the interval [m_E; M_E] with nbin bins
    Arguments:
        
    Parameters
    ----------
    q : array_like
        array of shape (N,) storing the scaled binding energy of 
        the selected particles
    m_E : float
        lower bound of the interval where to look for the minima
    M_E : float
        upper bound of the interval where to look for the minima
    nbins : float
        number of bins in the interval used to bin the distribution q
    
    Returns
    ----------
    array with the position of the minima of the distribution q, along with their values (NB: The values do depend on nbins)
    """

    #Minimum number of particles to perform a reliable Jcirc decomposition
    if len(q)>=1e4:
        Npart_min=1000
    elif 1e3<=len(q)<1e4:
        Npart_min=100
    else:
        Npart_min=10
    
    MinPart = max(Npart_min, 0.01*len(q))
    arr = q[(q>=m_E)*(q<=M_E)]
    #Build the histogram
    hist = np.histogram(arr, bins=np.linspace(m_E, M_E, nbins))

    #Evaluate the increment on both sides A
    diff = hist[0][1:]-hist[0][:-1]
    left = diff[:-1]
    right = diff[1:]
    #Find the minima
    id_E = np.where(((left<0)*(right>=0))+((left<=0)*(right>0)))

    #C
    R_part = np.array([np.sum(hist[0][i+1:]) for i in id_E[0]])
    id_E = id_E[0][R_part>MinPart]
    id_E_flag = [True]*len(id_E)
    
    
    #B
    for i, ids in enumerate(id_E):
        if len(hist[0])>ids+3:
            id_E_flag[i] *= hist[0][ids+3]>hist[0][ids+1]
        if ids > 0:
            id_E_flag[i] *= hist[0][ids-1]>hist[0][ids+1]

    id_E = id_E[id_E_flag]

    #if debug:
    #	print('Survived Energies:', hist[1][id_E+1])
    #	from matplotlib import pyplot as plt
    #	plt.bar(hist[1][:-1], hist[0], hist[1][1:]-hist[1][:-1], align='edge')
    #	plt.ylabel('Count')
    #	plt.xlabel('E/|Emax|')
    #	plt.show()		

    #Return the central position of the bins
    return 0.5*(hist[1][id_E+2]+hist[1][id_E+1]), hist[0][id_E+1]


def RefineMin(q, Vmin, D, Dmin, shrink):

    """
    It recursively refines a minimum Vmin of the energy distribution q, within the interval of size D, centred on Vmin. Each time the 
    refinement reduce the interval size of shrink as long as D>Dmin
    
    Parameters
    ----------
    q : array_like
        array of shape (N,) storing the scaled binding energy of 
        the selected particles
    Vmin : float
        value of the minimum (Energy) to refine
    D : float
        initial size of the energy interval around Vmin
    Dmin : float
        shortest interval size allowed
    shrink : float
        factor to reduce the interval size, at each cycle
        
    Returns
    ----------
    Vmin : float
        refined position of Vmin
    """
    
    arr=[]
    if D<=Dmin:
        if len(q)>=1e4:
            coe=0.5
        elif 1e3<=len(q)<1e4:
            coe=2
        else:
            coe=2.5
        while len(arr)==0:
            m_E = Vmin-coe*D 
            M_E = Vmin+coe*D
            arr = q[(q>=m_E)*(q<=M_E)]
            coe=coe+0.2
        Vmin = np.median(arr)

    while D > Dmin:
        if len(q)>=1e3:
            coe=1.5
        else:
            coe=4
        m_E = max(Vmin-coe*D, q.min()+D) 
        M_E = Vmin+coe*D
        D = D/shrink
        arr = q[(q>=m_E)*(q<=M_E)]
        hist = np.histogram(arr, bins=np.arange(m_E, M_E, D))
        hist_min=(hist[0][np.where(hist[0]!=0)]).min()
        pid = np.where(hist[0]==hist_min)[0][0]
        arr=arr[(arr>=hist[1][pid])*(arr<=(hist[1][pid+1]))]
        #Get the energy as the median within the selected bin
        Vmin = np.median(arr)


        #print ('Refining:', Vmin)
        #plt.bar(hist[1][:-1], hist[0], hist[1][1:]-hist[1][:-1], align='edge')
        #plt.show()

    return Vmin



#------Step 4: mirror point of the bulge------
def find_mirror_point(jzojc,masses,lim=0.3,dbin=0.01):
    """
    Mirror point eps0 of the bulge, following Kannan et al. (2015, MNRAS 452, 4347):
    the local maximum of the circularity distribution near zero or,
    if there is none, its inflection point (second derivative from
    negative to positive). Both are looked for in -lim < eps < lim
    on the smoothed distribution.

    A bulge that rotates is not centred on eps = 0. The mirror about eps0
    (in assign_label) keeps it as one bulge.

    Parameters
    ----------
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of the stars
        below Ecut (without the bar and the counter-rotating disc)
    masses : array_like
        array of shape (N,) storing the mass of these stars [Msun]
    lim : float
        the point is looked for in -lim < eps < lim
        (default value: 0.3, as in Kannan et al. 2015)
    dbin : float
        bin width of the circularity histogram
        (default value: 0.01, as in assign_label)

    Returns
    ----------
    eps0 : float
        mirror point; 0 if no point is found (the mirror of decomposition.py)
    kind : str
        "peak", "inflection" or "none"
    smooth : float
        smoothing width that was used
    """
    jzojc=np.asarray(jzojc,dtype=float)
    masses=np.asarray(masses,dtype=float)

    #too few stars to say anything: mirror about zero
    if len(jzojc)<10:
        return 0.0,"none",np.nan

    smooth=smoothing_width(jzojc,masses)
    if not smooth>0:
        return 0.0,"none",np.nan

    #mass-weighted histogram of circularity
    nbins=int(round(2.0/dbin))
    edges=np.linspace(-1.0,1.0,nbins+1)
    c=0.5*(edges[1:]+edges[:-1])
    hist=np.histogram(jzojc,bins=edges,weights=masses)[0].astype(float)

    #smoothed distribution, its slope and its curvature
    hist_s=gaussian_filter1d(hist,smooth/dbin,mode="constant")
    d1=np.gradient(hist_s,c)
    d2=np.gradient(d1,c)

    def crossings(y,downward):
        #positions where y changes sign (linear interpolation between bins)
        if downward:
            ids=np.where((y[:-1]>0)&(y[1:]<=0))[0]
        else:
            ids=np.where((y[:-1]<0)&(y[1:]>=0))[0]
        return c[ids]-y[ids]*(c[ids+1]-c[ids])/(y[ids+1]-y[ids])

    #local maximum: the slope goes from positive to negative
    peaks=crossings(d1,True)
    peaks=peaks[np.abs(peaks)<lim]
    if len(peaks)>0:
        #the one nearest zero
        return float(peaks[np.argmin(np.abs(peaks))]),"peak",smooth

    #inflection point: the second derivative goes from negative to positive
    inflections=crossings(d2,False)
    inflections=inflections[np.abs(inflections)<lim]
    if len(inflections)>0:
        #the one nearest zero
        return float(inflections[np.argmin(np.abs(inflections))]),"inflection",smooth

    #neither: mirror about zero as in decomposition.py
    return 0.0,"none",smooth



#------Step 5: circularity threshold between thin and thick disc------
def get_etacut(jzojc,jpojc,eb,mass,Ecut,smoothing=True,sigma=1,bar_mask=None,counter_mask=None,eps0=0.):
    
    """
    Obtain circularity threshold using method from Liang et al. 2024
    Input circularity, polarity and binding energy of disky particles to GMM
    Only set 2 components to be returned
    The one with smaller circularity distribution is thick disc
    While the other one is thin disc
    
    Parameters
    ----------
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of 
        the selected particles
    jpojc : array_like
        array of shape (N,) storing the polarity (jp/jc) of 
        the selected particles
    eb : array_like
        array of shape (N,) storing the scaled binding energy of 
        the selected particles
    mass : array_like
        array of shape (N,) storing the mass of 
        the selected particles [Msun]
    Ecut : float
        energy threshold
    smoothing : bool
        if smooth curves to obtain intersection (threshold) (default value: True)
    sigma : float
        smoothing lever (default value: 1)
    bar_mask : array_like of bool or None
        array of shape (N,), True for bar stars (from select_bar)
    counter_mask : array_like of bool or None
        array of shape (N,), True for the stars of the counter-rotating disc
        (from select_counter_disc)
    eps0 : float
        mirror point of the bulge (from find_mirror_point) (default value: 0)
        
    Returns
    ----------
    eta_cut : float
        circulartiy threshold
    """
    #Separate disky stars based on Zana's method
    #Disky stars are the stars that are left after the bar, the counter-rotating disc,
    #the bulge and the halo are taken out
    temp_label=assign_label(eb,jzojc,mass,Ecut,etacut=None,bar_mask=bar_mask,counter_mask=counter_mask,eps0=eps0)
    #Disky stars' label is assigned as -1
    non_sph=np.where(temp_label==-1)
    
    #Two components with more than 30 particles each are needed (see below)
    #With fewer disky stars there is no threshold
    if len(non_sph[0])<=60:
        eta_cut=0.
        print('Etacut = ', eta_cut)
        
        return eta_cut
    
    #GMM setting
    #n_init=10 adapted from Du et al. 2019
    #Separating discs by n_components=2
    aclus = GMM(n_components=2, covariance_type='full', n_init=10)
    data=(np.array([jzojc,jpojc,eb]).T)[non_sph]
    aclus.fit(data)
    GMMlabel = aclus.predict(data)
    
    #GMM label, which is random
    #Here 0 doesn't mean smaller one since it's random
    #Bin circularity for different gaussian components
    min_val=0
    max_val=1.
    #n_bins = int(np.sqrt(len(data.T[0])))  # or use another method to determine bin count
    #bins = np.linspace(min_val, max_val, n_bins)
    hist,bins = np.histogram(data.T[0], bins="auto",range=(min_val,max_val))


    hist1 = np.histogram(data.T[0][np.where(GMMlabel==0)], bins=bins)
    hist2 = np.histogram(data.T[0][np.where(GMMlabel==1)], bins=bins)
    
    
    if len(np.where(GMMlabel==0)[0])<=30 or len(np.where(GMMlabel==1)[0])<=30:
        eta_cut=0.
        print('Etacut = ', eta_cut)
        
        return eta_cut
    
    
    
    #Get bin center and density at this bin
    x1=(hist1[1][1:]+hist1[1][:-1])/2
    y1=hist1[0]
    x2=(hist2[1][1:]+hist2[1][:-1])/2
    y2=hist2[0]

    x1=x1[y1>0]
    y1=y1[y1>0]
    x2=x2[y2>0]
    y2=y2[y2>0]
    
    if len(y1)==0 or len(y2)==0:
        eta_cut=0.
        print('Etacut = ', eta_cut)
        return eta_cut
    
    #Get the maximum density and the corresponding bin for two gaussian components
    tempy1=y1[np.where((y1!=y1[0])&(y1!=y1[-1])&(y1!=0))]
    tempy2=y2[np.where((y2!=y2[0])&(y2!=y2[-1])&(y2!=0))]

    if len(tempy1)==0 or len(tempy2)==0:
        eta_cut=0.
        print('Etacut = ', eta_cut)
        return eta_cut
    hmax1=x1[np.where(y1==tempy1.max())]
    hmax2=x2[np.where(y2==tempy2.max())]
    
    #Safety check: avoid multiple maximum values, which is rare
    if len(hmax1)>1:
        hmax1=np.mean(hmax1)
    if len(hmax2)>1:
        hmax2=np.mean(hmax2)
    
    
    #Check which corresponding circularity is larger
    #if gaussian components with label 0's corresponding circularity is larger
    #swith their label and binning again
    circ_m1=min(hmax1,hmax2)
    circ_m2=max(hmax1,hmax2)
    
    if not isinstance(circ_m1,float):
        circ_m1=circ_m1[0]
    if not isinstance(circ_m2,float):
        circ_m2=circ_m2[0]
    
    if hmax2==circ_m2:
        pass
    else:
            
        hist1 = np.histogram(data.T[0][np.where(GMMlabel==1)], bins=bins)
        hist2 = np.histogram(data.T[0][np.where(GMMlabel==0)], bins=bins)
        
        x1=(hist1[1][1:]+hist1[1][:-1])/2
        y1=hist1[0]
        x2=(hist2[1][1:]+hist2[1][:-1])/2
        y2=hist2[0]

        x1=x1[y1>0]
        y1=y1[y1>0]
        x2=x2[y2>0]
        y2=y2[y2>0]
        
        
        
        
        
    #Smoothing curves and find threshold
    if smoothing==True:
        x1,y1=smooth_curve(x1,y1,sigma=sigma)
        x2,y2=smooth_curve(x2,y2,sigma=sigma)
    
    x, y = intersection(x1, y1, x2, y2)

    
    
    #if there is multiple threshold or no threshold
    #use some criteria to reduce the number of threshold
    #for some cases there might be no threshold, which will return 0
    if len(x)==0:
        min1=np.min(x1)
        min2=np.min(x2)
        max1=np.max(x1)
        max2=np.max(x2)
        
        if (max1 <= circ_m2 and min2 >= circ_m1):
            eta_cut=((min2+max1)/2)
        else:
            eta_cut=0.
            print("strange intersect 0")
    elif len(x)>1:
        x_mask=np.where((x<=circ_m2)&(x>=circ_m1))
        if len(x[x_mask])==1:
            eta_cut=(x[x_mask][0])
        elif len(x[x_mask])>1:
            eta_cut=(np.mean(x[x_mask]))
            print("more than 1 intersect")
        elif len(x[x_mask])==0:
            eta_cut=0.
            print("strange intersect 1")
    else:
        x_mask=np.where((x<=circ_m2)&(x>=circ_m1))
        if len(x[x_mask])==0:
            eta_cut=0.
            print("strange intersect 1")
        else:
            eta_cut=x[0]
        
    
    print('Etacut = ', eta_cut)
        
    return eta_cut



#------Step 4 and 5: labels------
def assign_label(eb,jzojc,masses,Ecut,etacut=None,bar_mask=None,counter_mask=None,eps0=0.):
        
    """
    Using method from Liang et al.2024 to decompose galaxies into bulge,
    halo, thin disc and thick disc, after the bar and the counter-rotating
    disc are taken out
    
    The bulge is mirrored about the point eps0 (from find_mirror_point)
    instead of zero, so that a bulge with net rotation stays one bulge.
    The halo is mirrored about zero as before.
    
    With bar_mask=None, counter_mask=None and eps0=0 this is assign_label of
    decomposition.py, except for a few stars at very high circularity: the
    probability is 0 where the mirrored point falls below the lowest bin,
    where the spline of decomposition.py is extrapolated.
    
    Parameters
    ----------
    eb : array_like
        array of shape (N,) storing the scaled binding energy of 
        the selected particles
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of 
        the selected particles
    masses : array_like
        array of shape (N,) storing the mass of 
        the selected particles [Msun]
    Ecut : float
        energy threshold (from get_Ecut, with the stars that are left after
        the bar and the counter-rotating disc are taken out)
    etacut : float or bool
        circulartiy threshold (from get_etacut). If etacut=None, disky stars
        keep the label -1
    bar_mask : array_like of bool or None
        array of shape (N,), True for bar stars (from select_bar, in the
        order of the selected particles). If None, no star is taken out
    counter_mask : array_like of bool or None
        array of shape (N,), True for the stars of the counter-rotating disc
        (from select_counter_disc). If None, no star is taken out
    eps0 : float
        mirror point of the bulge (from find_mirror_point)
        (default value: 0, the mirror of decomposition.py)
        
    Returns
    ----------
    labels_4comp : the label index for selected particles
                    Bulge=1
                    Halo=2
                    Thin Disc=3
                    Thick Disc=4
                    Bar=5
                    Counter-rotating Disc=6
                If one need to find etacut, or only separate spheroid and disc,
                those particles with label=-1 are disky stars
    """
    eb=np.asarray(eb,dtype=float)
    jzojc=np.asarray(jzojc,dtype=float)
    masses=np.asarray(masses,dtype=float)

    #create empty label
    labels_4comp=np.zeros(len(eb))-1

    #Bar and counter-rotating disc are taken out first
    #Everything below is done with the stars that are left
    left=np.ones(len(eb),dtype=bool)
    if bar_mask is not None:
        bar_mask=np.asarray(bar_mask,dtype=bool)
        labels_4comp[bar_mask]=5
        left=left&(~bar_mask)
    if counter_mask is not None:
        counter_mask=np.asarray(counter_mask,dtype=bool)
        labels_4comp[counter_mask&left]=6
        left=left&(~counter_mask)

    #separate energy into low energy component and high energy component
    #details for the reason can be seen in Zana et al. 2022 or Liang et al. 2024
    E_low = left&(eb<=Ecut)
    E_high = left&(eb>Ecut)

    #The seed is fixed for reproducibility
    np.random.seed(42)

    #Bulge: mirror about eps0
    if E_low.sum()>1:
        dist_low = np.histogram(jzojc[E_low], bins=np.arange(np.nanmin(jzojc[E_low]), np.nanmax(jzojc[E_low]), 0.01), weights=masses[E_low])

        if len(dist_low[0])>=4:
            AboveMirror = jzojc[E_low]>eps0
            c = 0.5*(dist_low[1][1:]+dist_low[1][:-1])
            #calculate distribution function of circularity
            Bspl = UnivariateSpline(c, dist_low[0], s=0)
            #calculate mirrored circularity distribution function
            #(zero where the mirrored point is below the lowest bin: no stars there)
            mirrored = 2*eps0-jzojc[E_low][AboveMirror]
            yBspl = np.where(mirrored>=c[0], Bspl(mirrored), 0.)
            #Calculate the probability for particles with circularity larger than eps0
            #that will assign to be bulge by the distribution function mirrored about eps0
            p = yBspl/np.maximum(Bspl(jzojc[E_low][AboveMirror]), 1e-300)
            #[0;1)
            ra = np.random.random(len(yBspl))
            id_pos = np.where(E_low&(jzojc>eps0))[0]
            #MCMC sampling
            id_b = id_pos[ra<=p]
            #All particles with circularity smaller than eps0 are bulge star
            bulge = np.where(E_low&(jzojc<=eps0))
            
            bulge = np.concatenate((bulge[0], id_b))
            labels_4comp[bulge]=1

    #Similar to bulge but only do that when there is a halo in galaxy, i.e. Ecut<0
    #The halo is mirrored about zero
    if Ecut<0 and E_high.sum()>1:
        #Halo
        dist_high = np.histogram(jzojc[E_high], bins=np.arange(np.nanmin(jzojc[E_high]), np.nanmax(jzojc[E_high]), 0.01), weights=masses[E_high])

        if len(dist_high[0])>=4:
            PositiveCirc = jzojc[E_high]>0
            c = 0.5*(dist_high[1][1:]+dist_high[1][:-1])
            Hspl = UnivariateSpline(c, dist_high[0], s=0)
            #(zero where the mirrored point is below the lowest bin: no stars there)
            mirrored = -jzojc[E_high][PositiveCirc]
            yHspl = np.where(mirrored>=c[0], Hspl(mirrored), 0.)

            #Ratio between negative tail and positive part
            p = yHspl/Hspl(jzojc[E_high][PositiveCirc])
            ra = np.random.random(len(yHspl))
            id_pos = np.where(E_high&(jzojc>0))[0]
            id_h = id_pos[ra<=p]

            halo = np.where(E_high&(jzojc<=0))
            halo = np.concatenate((halo[0], id_h))
            labels_4comp[halo]=2
    
    #One need to find threshold to separate disky stars into thin disc and thick disc
    #Otherwise, these disky stars will be labeled as -1
    #One can use standard choice: 0.7
    if etacut is None:
        return labels_4comp
    
    #Disky stars are the stars that are left: not bar, counter-rotating disc, bulge or halo
    #Disky stars with circularity larger than threshold will be assigned as thin disc
    #Disky stars with circularity smaller than threshold will be assigned as thick disc
    #Requiring there at least 100 particles for thin and thick discs
    #If one of them can't satisfy this, they will be assign as the other disky components
    #If both of them can't satify this, they will be assigned as bulge or halo by their energy
    #One can change or delete this requirement
    disky=labels_4comp==-1
    ThinDisk=disky&(jzojc>=etacut)
    ThickDisk=disky&(jzojc<etacut)

    if ThinDisk.sum()<100 and ThickDisk.sum()<100:
        labels_4comp[disky&(eb>Ecut)]=2
        labels_4comp[disky&(eb<=Ecut)]=1
    elif ThinDisk.sum()<100:
        labels_4comp[disky]=4
    elif ThickDisk.sum()<100:
        labels_4comp[disky]=3
    else:
        labels_4comp[ThinDisk]=3
        labels_4comp[ThickDisk]=4

    #Require there at least 30 particles for bulges and halos
    #If one of them can't satisfy this, they will be assign as the other spheroidal components
    #One can change or delete this requirement
    Bulge=np.where(labels_4comp==1)
    Halo=np.where(labels_4comp==2)
    if len(Bulge[0])<30 and len(Halo[0])>=30:
        labels_4comp[Bulge]=2
    elif len(Bulge[0])>=30 and len(Halo[0])<30:
        labels_4comp[Halo]=1

    return labels_4comp



#------Step 6: a0 of the thin disc------
def _mass_below(x,a0):
    """
    Fraction of the mass with (1 - eps) < x for p(eps) = a0 * E1(a0 * (1 - eps))

    It is the integral of the formula:  1 - exp(-a0 x) + a0 x E1(a0 x)
    """
    y=np.maximum(a0*x,1e-300)
    return y*exp1(y)+1.0-np.exp(-y)


def get_a0(jzojc,masses,labels_4comp,etacut,dbin=0.01,min_bins=3,min_stars=100):
    """
    How much does the thin disc look like a real thin disc?  One number: a0

    The circularity distribution of the thin disc is compared with

        p(eps) = a0 * E1( a0 * (1 - eps) ),   E1(x) = integral from x to infinity of exp(-t)/t dt

    which is the distribution of an exponential disc of constant thickness
    in a flat rotation curve, with a0 = v_c^2 / sigma_R^2 at the centre.
    A higher a0 means a narrower distribution piled up near eps = 1, i.e. the
    disc is more like a real thin disc.

    Only the rising side, etacut <= eps < peak, is fitted. The top of the
    distribution (the peak and above, including the stars with eps > 1) is
    blurred and is not used.

    Parameters
    ----------
    jzojc : array_like
        array of shape (N,) storing the circularity (jz/jc) of 
        the selected particles
    masses : array_like
        array of shape (N,) storing the mass of 
        the selected particles [Msun]
    labels_4comp : array_like
        array of shape (N,) storing the labels from assign_label;
        the thin disc is label 3
    etacut : float
        circulartiy threshold between thin and thick disc (from get_etacut)
    dbin : float
        bin width of the circularity histogram (default value: 0.01)
    min_bins : int
        smallest number of bins between etacut and the peak for a fit
        (default value: 3)
    min_stars : int
        smallest number of thin-disc particles for a fit
        (default value: 100, as for the discs in assign_label)

    Returns
    ----------
    a0 : float
        higher a0 = more like a real thin disc
        np.nan if there is no thin disc or the fit is not possible
    """
    jzojc=np.asarray(jzojc,dtype=float)
    masses=np.asarray(masses,dtype=float)
    labels_4comp=np.asarray(labels_4comp)

    if etacut is None or not np.isfinite(etacut):
        return np.nan

    #Thin-disc stars
    thin=(labels_4comp==3)&np.isfinite(jzojc)
    if thin.sum()<min_stars:
        return np.nan
    e=jzojc[thin]
    m=masses[thin]

    #Peak of the thin-disc distribution (running mean over 3 bins)
    #The circularity from get_kinematics goes up to 1.5
    grid=np.round(np.arange(0.0,1.5+0.5*dbin,dbin),6)
    hist=np.histogram(e,bins=grid,weights=m)[0]
    smooth=np.convolve(hist,np.ones(3)/3.0,mode="same")
    #The fit stops at the left edge of the peak bin; the formula ends at eps = 1
    upper=min(float(grid[np.argmax(smooth)]),1.0)

    #Bins of the rising side: etacut <= eps < peak
    edges=np.concatenate(([etacut],grid[(grid>etacut+1e-9)&(grid<=upper+1e-9)]))
    if len(edges)-1<min_bins:
        return np.nan
    h=np.histogram(e,bins=edges,weights=m)[0]
    if h.sum()<=0:
        return np.nan
    h=h/h.sum()

    #Probability of each bin from the formula, normalised inside the fitted range
    x_hi=1.0-edges[:-1]
    x_lo=1.0-edges[1:]

    def minus_log_likelihood(a0):
        p=_mass_below(x_hi,a0)-_mass_below(x_lo,a0)
        p=p/(_mass_below(1.0-etacut,a0)-_mass_below(1.0-upper,a0))
        return -np.sum(h*np.log(np.maximum(p,1e-300)))

    #One free number: a0 (binned maximum likelihood)
    res=minimize_scalar(minus_log_likelihood,bounds=(0.02,300.0),method="bounded",
                        options=dict(xatol=1e-8))
    a0=float(res.x)
    print('a0 = ', a0)

    return a0



#------Step 0 to 7: the whole decomposition of one galaxy------
def decompose_galaxy(subhalo_data,particle_data,RmaxoRhalf=5,savename=None):
    """
    Decompose one galaxy into bulge, halo, thin disc, thick disc, bar and
    counter-rotating disc, and return (and save) the membership and the
    kinematics of its stars
    
    Steps
        0. kinematics                                           (get_kinematics)
        1. bar                                                  (select_bar)
        2. counter-rotating disc                                (select_counter_disc)
        3. Ecut of the stars that are left                      (get_Ecut)
        4. bulge below Ecut, mirrored about eps0; halo above    (find_mirror_point, assign_label)
        5. the stars that are left: thin and thick disc         (get_etacut, assign_label)
        6. a0 of the thin disc                                  (get_a0)
        7. membership and kinematics are returned, and saved if savename is given
    
    Parameters
    ----------
    subhalo_data, particle_data : dict_like
        the same dictionaries as for get_kinematics
    RmaxoRhalf : The maximal distance for stellar particles in the calculation,
                 which scaled by half-stellar-mass radius (Default value: 5)
    savename : str or None
        if given, the results are saved in this file with np.savez
        (default value: None, nothing is saved)
    
    Returns
    ----------
    result : dict_like
        membership
        "decom_mask"    -- array of shape (N_star,), in the order of the stellar
                           particles of the subhalo: -99 for particles that are
                           not selected by get_kinematics, otherwise the label
                           Bulge=1, Halo=2, Thin Disc=3, Thick Disc=4, Bar=5,
                           Counter-rotating Disc=6
        "decomposition" -- array of shape (N,), the labels of the selected particles
        kinematics of the selected particles (as returned by get_kinematics)
        "jzojc", "jpojc", "eb" -- circularity, polarity, scaled binding energy
        "pos", "vel", "mass"   -- position [kpc], velocity [kpc/Gyr], mass [Msun]
        "TUratio"              -- virial ratio 2T/U
        thresholds and fit
        "Ecut"   -- energy threshold
        "Etacut" -- circulartiy threshold between thin and thick disc
        "eps0"   -- mirror point of the bulge, "eps0_kind" -- "peak", "inflection" or "none"
        "a0"     -- a0 of the thin disc (nan if there is none)
        mass fractions of the selected particles
        "f_Bulge", "f_Halo", "f_ThinDisk", "f_ThickDisk", "f_Bar", "f_CounterDisk"
        bar and counter-rotating disc
        "has_bar", "A2max", "Rbar" [kpc], "Omega_p" [rad/Gyr], "Rcr" [kpc]
        "has_counter", "eps_peak", "eps_valley" -- retrograde peak and valley
    """
    
    #-----------Step 0: kinematics-----------
    jzojc_s,jpojc_s,eb_s,pos_s,vel_s,mass_s,decom_mask,TUratio_s=get_kinematics(subhalo_data,particle_data,RmaxoRhalf=RmaxoRhalf)
    #stars selected by get_kinematics; the arrays with _s are in this order
    selected=decom_mask!=-99
    
    #-----------Step 1: bar-----------
    bar_mask,bar_info=select_bar(subhalo_data,particle_data,decom_mask,RmaxoRhalf=RmaxoRhalf)
    bar_s=bar_mask[selected]
    
    #-----------Step 2: counter-rotating disc-----------
    counter_s,counter_info=select_counter_disc(jzojc_s,mass_s,bar_mask=bar_s)
    
    #-----------Step 3: Ecut from the stars that are left-----------
    left=~(bar_s|counter_s)
    Ecut=get_Ecut(eb_s[left],mass_s[left])
    
    #-----------Step 4: mirror point of the bulge, from the left stars below Ecut-----------
    low=left&(eb_s<=Ecut)
    eps0,eps0_kind,smooth=find_mirror_point(jzojc_s[low],mass_s[low])
    print('eps0 = ', eps0, '(%s)'%eps0_kind)
    
    #-----------Step 5: thin and thick disc from the stars that are left-----------
    eta_cut=get_etacut(jzojc_s,jpojc_s,eb_s,mass_s,Ecut,smoothing=True,sigma=1,bar_mask=bar_s,counter_mask=counter_s,eps0=eps0)
    #labels of step 1, 2, 4 and 5
    decomposition=assign_label(eb_s,jzojc_s,mass_s,Ecut,eta_cut,bar_mask=bar_s,counter_mask=counter_s,eps0=eps0)
    
    #-----------Step 6: a0 of the thin disc-----------
    a0=get_a0(jzojc_s,mass_s,decomposition,eta_cut)
    
    #-----------Step 7: membership and kinematics-----------
    #membership in the order of the stellar particles of the subhalo
    decom_mask[selected]=decomposition
    
    Mtot=mass_s.sum()
    result={"decom_mask":decom_mask,"decomposition":decomposition,
            "jzojc":jzojc_s,"jpojc":jpojc_s,"eb":eb_s,"pos":pos_s,"vel":vel_s,"mass":mass_s,
            "TUratio":TUratio_s,
            "Ecut":float(Ecut),"Etacut":float(eta_cut),"eps0":float(eps0),"eps0_kind":eps0_kind,"a0":a0,
            "f_Bulge":mass_s[decomposition==1].sum()/Mtot,"f_Halo":mass_s[decomposition==2].sum()/Mtot,
            "f_ThinDisk":mass_s[decomposition==3].sum()/Mtot,"f_ThickDisk":mass_s[decomposition==4].sum()/Mtot,
            "f_Bar":mass_s[decomposition==5].sum()/Mtot,"f_CounterDisk":mass_s[decomposition==6].sum()/Mtot,
            "has_bar":bool(bar_info["has_bar"]),"A2max":bar_info["A2max"],"Rbar":bar_info["Rbar"],
            "Omega_p":bar_info.get("Omega_p",np.nan),"Rcr":bar_info.get("Rcr",np.nan),
            "has_counter":bool(counter_s.any()),"eps_peak":counter_info.get("eps_peak",np.nan),
            "eps_valley":counter_info.get("eps_valley",np.nan)}
    
    #save everything in one file
    if savename is not None:
        np.savez(savename,**result)
        print("saved in", savename)
    
    return result



#------Plot functions------
def plot_part_all(ax,pos,Masses,vels,binmax,binwidth,vmin,vmax,edge=True,fontsize=20,xlabel=False,ylabel=False):

    total_angular_momentum = np.sum(np.cross(pos, vels * Masses[:, np.newaxis]), axis=0)/np.sum(Masses)
    z_axis = total_angular_momentum / np.linalg.norm(total_angular_momentum)


    newcoord=align_coordinates_with_angular_momentum(pos,z_axis)
    coordx=newcoord.T[0]
    coordy=newcoord.T[1]
    coordz=newcoord.T[2]


    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_major_locator(LinearLocator(numticks=5))
    if edge==True:
        ax.yaxis.set_major_locator(LinearLocator(numticks=3))
    else:
        ax.yaxis.set_major_locator(LinearLocator(numticks=5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.0f}'))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.0f}'))

    xbinned = [-binmax, binmax]  # kpc
    ybinned = [-binmax, binmax]
    zbinned = [-binmax/3.3, binmax/3.3]

    range_bin = [xbinned,ybinned]
    extent = [xbinned[0], xbinned[1], ybinned[0], ybinned[1]]
    range_bin2 = [xbinned,zbinned]
    extent2 = [xbinned[0], xbinned[1], zbinned[0], zbinned[1]]


    xnbin = (xbinned[1] - xbinned[0])/binwidth
    ynbin = (ybinned[1] - ybinned[0])/binwidth
    znbin = (zbinned[1] - zbinned[0])/binwidth

    nbins = np.array([np.ceil(xnbin).astype(int), np.ceil(ynbin).astype(int)])
    nbins2 = np.array([np.ceil(xnbin).astype(int), np.ceil(znbin).astype(int)])
    
    if edge==True:
        R, tedges, zedges = np.histogram2d(coordx,coordz, weights = Masses/binwidth/binwidth, bins=nbins2, range=range_bin2,density=False)
       #R = R/np.sum(R)
        skill = np.where(R == 0.)
        R[skill] = 1
        R = np.log10(R)
       #minmaxdens = [np.min(R), np.max(R)]
        skill = np.where(R.T == 0.)
        alpha_mask=np.ones((R.T.shape[0],R.T.shape[1]))
        alpha_mask[skill]=0
        ax.imshow(R.T, cmap='coolwarm', interpolation='spline16', extent=extent2, origin='lower',
                           aspect='auto',vmin=vmin,vmax=vmax,alpha=alpha_mask)
        if xlabel==True:
            ax.set_xlabel('X [kpc]',fontsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize)
        else:
            ax.tick_params(axis='x', labelsize=0)
        if ylabel==True:
            ax.set_ylabel('Z [kpc]',fontsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize)
        else:
            ax.tick_params(axis='y', labelsize=0)
    else:
        R, tedges, zedges = np.histogram2d(coordx,coordy, weights = Masses/binwidth/binwidth, bins=nbins, range=range_bin,density=False)
        #R = R/np.sum(R)
        skill = np.where(R == 0.)
        R[skill] = 1
        R = np.log10(R)
        #minmaxdens = [np.min(R), np.max(R)]

        skill = np.where(R.T == 0.)
        alpha_mask=np.ones((R.T.shape[0],R.T.shape[1]))
        alpha_mask[skill]=0
        ax.imshow(R.T, cmap='coolwarm', interpolation='spline16', extent=extent, origin='lower',
                            aspect='auto',vmin=vmin,vmax=vmax,alpha=alpha_mask)
        if xlabel==True:
            ax.set_xlabel('X [kpc]',fontsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize)
        else:
            ax.tick_params(axis='x', labelsize=0)
        if ylabel==True:
            ax.set_ylabel('Y [kpc]',fontsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize)
        else:
            ax.tick_params(axis='y', labelsize=0)


def image_plot(pos_s,mass_s,vel_s,decomposition,ID,snap,index):
    #6 components (bulge, halo, thin disc, thick disc, bar, counter-rotating disc) and the total
    #each component is shown face-on and edge-on by its own angular momentum (see plot_part_all)
    ncomp=6
    fig = plt.figure(figsize=(42, 8))
    gs = gridspec.GridSpec(2, ncomp+1, height_ratios=[0.85, 0.25])

    # Define axes for each subplot
    ax = []
    for i in range(2):
        ax_row = []
        for j in range(ncomp+1):
            ax_row.append(fig.add_subplot(gs[i, j]))
        ax.append(ax_row)
    # Set equal aspect for all subplots except the last row

    for j in range(ncomp+1):
        ax[0][j].set(adjustable="box", aspect="equal")


    vmin=np.log10(mass_s.min()/0.2/0.2/(1+cons.z)**2)
    vmax=np.log10(np.sum(mass_s)/1500/0.2/0.2/(1+cons.z)**2)
    rmax=np.sqrt(np.sum(pos_s**2,axis=1)).max()
    for i in range(ncomp):
        mask= (decomposition == (i+1))
        #a component without particles (e.g. no bar) is left empty
        if mask.sum()==0:
            ax[0][i].tick_params(axis='both', labelsize=0)
            ax[1][i].tick_params(axis='both', labelsize=0)
            continue
        if i==0:
            plot_part_all(ax[0][i],pos_s[mask],mass_s[mask],vel_s[mask],binmax=rmax,binwidth=0.2/(1+cons.z),edge=False,vmin=vmin, vmax=vmax,ylabel=True)
            plot_part_all(ax[1][i],pos_s[mask],mass_s[mask],vel_s[mask],binmax=rmax,binwidth=0.2/(1+cons.z),edge=True,vmin=vmin, vmax=vmax,ylabel=True,xlabel=True)
        else:
            plot_part_all(ax[0][i],pos_s[mask],mass_s[mask],vel_s[mask],binmax=rmax,binwidth=0.2/(1+cons.z),edge=False,vmin=vmin, vmax=vmax)
            plot_part_all(ax[1][i],pos_s[mask],mass_s[mask],vel_s[mask],binmax=rmax,binwidth=0.2/(1+cons.z),edge=True,vmin=vmin, vmax=vmax,xlabel=True)
    plot_part_all(ax[0][ncomp],pos_s,mass_s,vel_s,binmax=rmax,binwidth=0.2/(1+cons.z),edge=False,vmin=vmin, vmax=vmax)
    plot_part_all(ax[1][ncomp],pos_s,mass_s,vel_s,binmax=rmax,binwidth=0.2/(1+cons.z),edge=True,vmin=vmin, vmax=vmax,xlabel=True)

    ax[0][0].text(s=r"Bulge $f$=%.2f"%(mass_s[decomposition==1].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][0].transAxes,color="darkred",fontsize=20)
    ax[0][1].text(s=r"Halo $f$=%.2f"%(mass_s[decomposition==2].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][1].transAxes,color="red",fontsize=20)
    ax[0][2].text(s=r"ThinDisk $f$=%.2f"%(mass_s[decomposition==3].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][2].transAxes,color="blue",fontsize=20)
    ax[0][3].text(s=r"ThickDisk $f$=%.2f"%(mass_s[decomposition==4].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][3].transAxes,color="darkgreen",fontsize=20)
    ax[0][4].text(s=r"Bar $f$=%.2f"%(mass_s[decomposition==5].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][4].transAxes,color="purple",fontsize=20)
    ax[0][5].text(s=r"CounterDisk $f$=%.2f"%(mass_s[decomposition==6].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][5].transAxes,color="darkorange",fontsize=20)

    ax[0][ncomp].text(s=r"z=%.3f, ID=%d  Total"%(cons.z, ID),x=0.03,y=0.9,transform = ax[0][ncomp].transAxes,color="black",fontsize=20)
    ax[0][ncomp].text(s=r"$\log_{10} M_{*,r<5r_{\rm h}}/M_\odot$=%.2f"%(np.log10(mass_s.sum())),x=0.03,y=0.8,transform = ax[0][ncomp].transAxes,color="black",fontsize=20)


    axadd = fig.add_axes([0.91, 0.12, 0.01, 0.755])
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cb = matplotlib.colorbar.ColorbarBase(axadd, cmap=plt.cm.coolwarm,norm=norm,orientation='vertical')
    cb.set_label('$\log_{10} \Sigma_*/(M_\odot kpc^{-2})$',fontsize=20)
    axadd.tick_params(axis='x', labelsize=20)
    plt.subplots_adjust(wspace=0.08,hspace=0.1)
    plt.savefig("./Figures/snap%d_%d_%d.pdf"%(snap,ID,index), dpi=100, bbox_inches="tight")
    plt.close()





def plot_part_all_sph(ax,pos,Masses,vels,r_size,vmin,vmax,edge=True,fontsize=20,xlabel=False,ylabel=False):

    total_angular_momentum = np.sum(np.cross(pos, vels * Masses[:, np.newaxis]), axis=0)/np.sum(Masses)
    z_axis = total_angular_momentum / np.linalg.norm(total_angular_momentum)


    newcoord=align_coordinates_with_angular_momentum(pos,z_axis)


    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_major_locator(LinearLocator(numticks=5))
    if edge==True:
        ax.yaxis.set_major_locator(LinearLocator(numticks=3))
    else:
        ax.yaxis.set_major_locator(LinearLocator(numticks=5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.0f}'))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.0f}'))


    if edge==True:
        tt=90
        z_scale=3
    else:
        tt=0
        z_scale=1
    qv_gas = QuickView(
        pos=newcoord,
        mass=Masses,
        plot=False,
        r="infinity",
        p=0,
        t=tt,
        xsize=1500,
        ysize=1500,
        extent=[-r_size,r_size,-r_size/z_scale,r_size/z_scale],
        x=0,
        y=0,
        z=0,
        nb=4,
    )
    img_gas = qv_gas.get_image()
    ext_gas = qv_gas.get_extent()
    
    if edge==True:
        skill = np.where(img_gas <= vmin)
        img_mask=np.ones((img_gas.T.shape[0],img_gas.T.shape[1]))
        img_mask[skill]=0
        ax.imshow(img_gas ,vmin=vmin,vmax=vmax,cmap='coolwarm', extent=ext_gas,interpolation='spline16',origin='lower',
                           aspect='auto',alpha=img_mask)

        if xlabel==True:
            ax.set_xlabel('X [kpc]',fontsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize)
        else:
            ax.tick_params(axis='x', labelsize=0)
        if ylabel==True:
            ax.set_ylabel('Z [kpc]',fontsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize)
        else:
            ax.tick_params(axis='y', labelsize=0)
    else:
        skill = np.where(img_gas <= vmin)
        img_mask=np.ones((img_gas.T.shape[0],img_gas.T.shape[1]))
        img_mask[skill]=0
        ax.imshow(img_gas ,vmin=vmin,vmax=vmax,cmap='coolwarm', extent=ext_gas,interpolation='spline16',origin='lower',
                           aspect='auto',alpha=img_mask)
    
        if xlabel==True:
            ax.set_xlabel('X [kpc]',fontsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize)
        else:
            ax.tick_params(axis='x', labelsize=0)
        if ylabel==True:
            ax.set_ylabel('Y [kpc]',fontsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize)
        else:
            ax.tick_params(axis='y', labelsize=0)





def image_plot_sph(pos_s,mass_s,vel_s,decomposition,ID,snap,index):
    #6 components (bulge, halo, thin disc, thick disc, bar, counter-rotating disc) and the total
    #each component is shown face-on and edge-on by its own angular momentum (see plot_part_all_sph)
    ncomp=6
    fig = plt.figure(figsize=(42, 8))
    gs = gridspec.GridSpec(2, ncomp+1, height_ratios=[0.75, 0.25])

    # Define axes for each subplot
    ax = []
    for i in range(2):
        ax_row = []
        for j in range(ncomp+1):
            ax_row.append(fig.add_subplot(gs[i, j]))
        ax.append(ax_row)
    # Set equal aspect for all subplots except the last row

    for j in range(ncomp+1):
        ax[0][j].set(adjustable="box", aspect="equal")


    vmin=np.log10(mass_s.min()/0.2/0.2/(1+cons.z)**2)
    vmax=np.log10(np.sum(mass_s)/1500/0.2/0.2/(1+cons.z)**2)
    rmax=1.2*np.sqrt(np.sum(pos_s**2,axis=1)).max()
    for i in range(ncomp):
        mask= (decomposition == (i+1))
        #a component without particles (e.g. no bar) is left empty
        if mask.sum()==0:
            ax[0][i].tick_params(axis='both', labelsize=0)
            ax[1][i].tick_params(axis='both', labelsize=0)
            continue
        if i==0:
            plot_part_all_sph(ax[0][i],pos_s[mask],mass_s[mask],vel_s[mask],r_size=rmax,edge=False,vmin=vmin, vmax=vmax,ylabel=True)
            plot_part_all_sph(ax[1][i],pos_s[mask],mass_s[mask],vel_s[mask],r_size=rmax,edge=True,vmin=vmin, vmax=vmax,ylabel=True,xlabel=True)
        else:
            plot_part_all_sph(ax[0][i],pos_s[mask],mass_s[mask],vel_s[mask],r_size=rmax,edge=False,vmin=vmin, vmax=vmax)
            plot_part_all_sph(ax[1][i],pos_s[mask],mass_s[mask],vel_s[mask],r_size=rmax,edge=True,vmin=vmin, vmax=vmax,xlabel=True)
    plot_part_all_sph(ax[0][ncomp],pos_s,mass_s,vel_s,r_size=rmax,edge=False,vmin=vmin, vmax=vmax)
    plot_part_all_sph(ax[1][ncomp],pos_s,mass_s,vel_s,r_size=rmax,edge=True,vmin=vmin, vmax=vmax,xlabel=True)

    ax[0][0].text(s=r"Bulge $f$=%.2f"%(mass_s[decomposition==1].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][0].transAxes,color="darkred",fontsize=20)
    ax[0][1].text(s=r"Halo $f$=%.2f"%(mass_s[decomposition==2].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][1].transAxes,color="red",fontsize=20)
    ax[0][2].text(s=r"ThinDisk $f$=%.2f"%(mass_s[decomposition==3].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][2].transAxes,color="blue",fontsize=20)
    ax[0][3].text(s=r"ThickDisk $f$=%.2f"%(mass_s[decomposition==4].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][3].transAxes,color="darkgreen",fontsize=20)
    ax[0][4].text(s=r"Bar $f$=%.2f"%(mass_s[decomposition==5].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][4].transAxes,color="purple",fontsize=20)
    ax[0][5].text(s=r"CounterDisk $f$=%.2f"%(mass_s[decomposition==6].sum()/mass_s.sum()),x=0.03,y=0.9,transform = ax[0][5].transAxes,color="darkorange",fontsize=20)

    ax[0][ncomp].text(s=r"z=%.3f, ID=%d  Total"%(cons.z, ID),x=0.03,y=0.9,transform = ax[0][ncomp].transAxes,color="black",fontsize=20)
    ax[0][ncomp].text(s=r"$\log_{10} M_{*,r<5r_{\rm h}}/M_\odot$=%.2f"%(np.log10(mass_s.sum())),x=0.03,y=0.8,transform = ax[0][ncomp].transAxes,color="black",fontsize=20)


    axadd = fig.add_axes([0.91, 0.12, 0.01, 0.755])
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cb = matplotlib.colorbar.ColorbarBase(axadd, cmap=plt.cm.coolwarm,norm=norm,orientation='vertical')
    cb.set_label('$\log_{10} \Sigma_*/(M_\odot kpc^{-2})$',fontsize=20)
    axadd.tick_params(axis='x', labelsize=20)
    plt.subplots_adjust(wspace=0.08,hspace=0.1)
    plt.show()
    #plt.savefig("./Figures/snap%d_%d_%d.pdf"%(snap,ID,index), dpi=100, bbox_inches="tight")
    #plt.close()

