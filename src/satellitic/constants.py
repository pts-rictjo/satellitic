lic_ = """
   Copyright 2026 Richard Tjörnhammar

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
import numpy as np
import numpy as xp
import numpy as jnp
from .special import strings_find
from .init import MU_EARTH_GRAV, R_EARTH_KM

try :
        import jax
        bUseJax = True
except ImportError :
        bUseJax = False
except OSError:
        bUseJax = False

if bUseJax :
    import jax
    import jax.numpy as xp
    import jax.numpy as jnp

celestial_types = {
'Star'      : 0 ,
'Planet'    : 1 ,
'Moon'      : 2 ,
'Satellit'  : 3 ,
'Other'     : 4 ,
'Debris'	: 5 }

universal_constants = { 'G' : 6.674 * 10**(-11)	, # m3/(kg s2)	# gravitational constant
		'c' : 2.9979 * 10**8		, # m/s		# speed of light
		'h' : 6.626 * 10**(-34) 	, # J-s		# plancks constant
		'MH': 1.673 * 10**(-27) 	, # kg		# mass of hydrogen atom
		'Me': 9.109 * 10**(-31) 	, # kg		# mass of an electron
		'Rinf': 1.0974 * 10**7  	, # m−1		# Rydbergs constant
		'sigm': 5.670 * 10**(-8)	, # J/(s·m2 deg4) # Stefan-Boltzmann constant
		'Lmax': 2.898 * 10**(-3)	, # m K		# Wien’s law constant (λmaxT)
		'eV': 1.602 * 10**(-19) 	, # J 		# electron volt (energy)
		'ETNT': 4.2 * 10**9 		, # J			# energy equivalent of 1 ton TNT 
        }

constants_solar_system = { 'G' : 6.674 * 10**(-11)	, # m3/(kg s2)	# gravitational constant
	'c' : 2.9979 * 10**8		, # m/s		# speed of light
	'h' : 6.626 * 10**(-34) 	, # J-s		# plancks constant
	'MH': 1.673 * 10**(-27) 	, # kg		# mass of hydrogen atom
	'Me': 9.109 * 10**(-31) 	, # kg		# mass of an electron
	'Rinf': 1.0974 * 10**7  	, # m−1		# Rydbergs constant
	'sigm': 5.670 * 10**(-8)	, # J/(s·m2 deg4) # Stefan-Boltzmann constant
	'Lmax': 2.898 * 10**(-3)	, # m K		# Wien’s law constant (λmaxT)
	'eV': 1.602 * 10**(-19) 	, # J 		# electron volt (energy)
	'ETNT': 4.2 * 10**9 		, # J			# energy equivalent of 1 ton TNT
	'AU': 1.496 * 10**11 		, # m 		# astronomical unit
	'ly': 9.461 * 10**15		, # m 		# Light-year
	'pc': 3.086 * 10**16		, # m 		# parsec
	'lpc': 3.262 			, # m		# * LIGHTYEARS ( also parsec )
	'y': 3.156 * 10**7		, # s			# sidereal year
	'MEarth': 5.974 * 10**24	, # kg 		# mass of Earth
	'REarth': 6.378 * 10**6	, # m 		# equatorial radius of Earth
	'vEarth': 1.119 * 10**4	, # m/s		# escape velocity of Earth
	'MSun': 1.989 * 10**30	, # kg 		# mass of Sun
	'RSun': 6.960 * 10**8		, # m 		# equatorial radius of Sun
	'LSun': 3.85*10**26		, # W 		# luminosity of Sun
	'S': 1.368 * 10**3 		, # W/m2 		# solar constant (flux of energy received at Earth)
    'DMoon': 384399*1000	, # m		# Distance from Moon <-> Earth
	'RMoon': 3474*1000*0.5	, # m		# Moon radius
	'TMoon': 29.5			, # days		# Moons earth orbit time (synodic month)
    'revMoon':27.3 			, # days		# Moons one complete revolution time
	'MMoon': 7.346 * 10**22 	, # kg		# Moon mass
    'J2' : 1.08262668e-3		, # J2 acceleration for LEO satellites
    'RE' : 6.378137e6		, # meters (equatorial)
    'MU_E' : 3.986004418e14	, # m^3 / s^2	# G*M
    'DLEO' : 1000e3		, # [ m ]
    'Earth-J2' : 1.08262668e-3	, # J2 acceleration for LEO satellites
    'Earth-R'  : 6.378137e6		, # meters (equatorial)
    'Earth-MU' : 3.986004418e14	, # m^3 / s^2	# G*M
	}


recommended_system_names = {'H' : 'Oneweb', 'A' : 'SpaceX', 'B' : 'Kuiper', 'D' : 'Telesat', 'I' : 'SES Astra LEO' }
systems_5Cs142dE_20241108 = {'A':[[525,28,120,53,0],
		[530,28,120,43,0],
		[535,24, 28,33,0],
		[535, 4, 27,33,0]],
           'B':[[590,28, 28,33,0],
		[610,36, 36,42,0],
		[630,34, 34,51.9,0]],
           'C':[[35786,1,1,0,0]],
           'D':[[1050,12,28,89,0]],
           'E':[[1414,8,6,52,0]],
           'F':[[range(450,900+1),81,range(1,8+1),[r*0.1 for r in range(990)],0]],
           'G':[[range(340,614+1),794,range(12,120+1),range(33,148+1),0]],
           'H':[[[600,1200],132,range(36,72+1),[i*0.1 for i in range(400,880)],0]],
           'I':[[8062,1,32,0,0],
		[8062,4,16,90,0],
		[8062,6,12,45,0]],
           'J':[[1175,18,48,86.5,0]],
           'K':[[355,24,124,50,0],
		[347,24,124,50.2,0]],
           'L':[[*a,0] for a in zip([500, 500, 600, 600, 700, 700, 800, 800, 900, 900, 1000, 1000, 1100, 1100, 1200, 1200, 1300, 1300, 1400, 1400, 8100, 8100, 8100, 8100, 8100, 8100, 8100, 8100, 12000, 12000, 12000, 12000, 12000, 12000, 12000, 12000, 16000, 16000, 16000, 16000, 16000, 16000, 16000, 16000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 20000, 23222, 23222] , [36, 36, 36, 36, 34, 34, 30, 30, 28, 28, 24, 24, 24, 24, 22, 24, 20, 20, 18, 18, 1, 12, 12, 12, 12, 12, 12, 12, 1, 12, 12, 12, 12, 12, 12, 12, 1, 12, 12, 12, 12, 12, 12, 12, 1, 12, 12, 12, 12, 12, 12, 12, 1, 12] , [36, 36, 32, 32, 32, 32, 32, 32, 30, 30, 24, 24, 24, 24, 24, 24, 24, 24, 20, 20, 96, 10, 10, 10, 10, 10, 10, 10, 96, 10, 10, 10, 10, 10, 10, 10, 96, 10, 10, 10, 10, 10, 10, 10, 96, 10, 10, 10, 10, 10, 10, 10, 96, 9] , [50, 85, 50, 85, 50, 85, 50, 85, 50, 85, 50, 85, 50, 85, 50, 89, 50, 85, 50, 85, 0, 15, 45, 60, 65, 70, 75, 80, 0, 15, 45, 60, 65, 70, 75, 80, 0, 15, 45, 60, 65, 70, 75, 80, 0, 15, 45, 60, 65, 70, 75, 80, 0, 56]) ],
           'M':[[*a,0] for a in zip( [340, 345, 350, 360, 525, 530, 535, 604, 614], [12, 18, 48, 48, 48, 30, 28, 28, 28] , [110, 110, 110, 120, 120, 120, 120, 12, 18] , [53, 46, 38, 97, 53, 43, 33, 148, 116] ) ]
}

systems_5Cs142dE = {\
	'A':[	(525,28,120,53,0), 
		 	(530,28,120,43,0), 
		 	(535,24, 28,33,0),
			(535, 4, 27,33,0)],
    'B':[	(590,28, 28,33,0),
			(610,36, 36,42,0),
			(630,34, 34,51.9,0)],
	'C':[	(35786,1,1,0,0)],
	'D':[	(1050, 12, 28, 89, 0)],
	'E':[	(1414, 8, 6, 52, 0)],
	'F':[	(450, 4, 1, 10, 77),
		 	(450, 4, 1, 25, 59),
		 	(450, 4, 1, 40, 41),
		 	(450, 4, 1, 50, 23),
		 	(450, 4, 1, 60, 5),
		 	(450, 8, 4, 97, 185),
		 	(650, 1, 8, 0, 5),
		 	(650, 4, 2, 20, 39),
		 	(650, 4, 2, 30, 16),
		 	(650, 4, 2, 45, 61),
		 	(650, 4, 2, 55, 84),
		 	(650, 8, 8, 97, 5),
		 	(900, 4, 1, 10, 77),
		 	(900, 4, 1, 25, 59),
		 	(900, 4, 1, 40, 41),
		 	(900, 4, 1, 50, 23),
		 	(900, 4, 1, 60, 5),
		 	(900, 8, 4, 98, 196)],
	'G':[	(340, 96, 110, 53, 340),
		 	(345, 96, 110, 46, 340),
		 	(350, 96, 110, 38, 340),
		 	(360, 60, 120, 96, 341),
		 	(525, 56, 120, 53, 0),
		 	(527, 28, 120, 43, 12),
		 	(530, 56, 120, 43, 0),
		 	(535, 56, 120, 33, 0),
		 	(540, 72, 22, 53, 2),
		 	(550, 72, 22, 53, 0),
		 	(560, 4, 43, 97, 75),
		 	(560, 6, 58, 97, 63),
		 	(570, 36, 20, 70, 0),
		 	(604, 24, 12, 148, 0),
		 	(614, 36, 18, 115, 0)],
	'H':[	(600, 32, 36, 55, 0),
		 	(1200, 32, 72, 40, 0),
		 	(1200, 32, 72, 55, 0),
		 	(1200, 36, 49, 87, 0)],
    'I':[	(8062,1,32,0,0) ,
			(8062,4,16,90,0),
			(8062,6,12,45,0)],
    'J':[	(1175,18,48,86.5,0)],
    'K':[	(355,24,124,50,0),
			(347,24,124,50.2,0) ],
	'L':[	(500, 36, 36, 50, 0),
		 	(500, 36, 36, 85, 0),
		 	(600, 36, 32, 50, 0),
		 	(600, 36, 32, 85, 0),
		 	(700, 34, 32, 50, 0),
		 	(700, 34, 32, 85, 0),
		 	(800, 30, 32, 50, 0),
		 	(800, 30, 32, 85, 0),
		 	(900, 28, 30, 50, 0),
		 	(900, 28, 30, 85, 0),
		 	(1000, 24, 24, 50, 0),
		 	(1000, 24, 24, 85, 0),
		 	(1100, 24, 24, 50, 0),
		 	(1100, 24, 24, 85, 0),
		 	(1200, 22, 24, 50, 0),
		 	(1200, 24, 24, 89, 0),
		 	(1300, 20, 24, 50, 0),
		 	(1300, 20, 24, 85, 0),
		 	(1400, 18, 20, 50, 0),
		 	(1400, 18, 20, 85, 0),
		 	(8100, 1, 96, 0, 0),
		 	(8100, 12, 10, 15, 0),
		 	(8100, 12, 10, 45, 0),
		 	(8100, 12, 10, 60, 0),
		 	(8100, 12, 10, 65, 0),
		 	(8100, 12, 10, 70, 0),
		 	(8100, 12, 10, 75, 0),
		 	(8100, 12, 10, 80, 0),
		 	(12000, 1, 96, 0, 0),
		 	(12000, 12, 10, 15, 0),
		 	(12000, 12, 10, 45, 0),
		 	(12000, 12, 10, 60, 0),
		 	(12000, 12, 10, 65, 0),
		 	(12000, 12, 10, 70, 0),
		 	(12000, 12, 10, 75, 0),
		 	(12000, 12, 10, 80, 0),
		 	(16000, 1, 96, 0, 0),
		 	(16000, 12, 10, 15, 0),
		 	(16000, 12, 10, 45, 0),
		 	(16000, 12, 10, 60, 0),
		 	(16000, 12, 10, 65, 0),
		 	(16000, 12, 10, 70, 0),
		 	(16000, 12, 10, 75, 0),
		 	(16000, 12, 10, 80, 0),
		 	(20000, 1, 96, 0, 0),
		 	(20000, 12, 10, 15, 0),
		 	(20000, 12, 10, 45, 0),
		 	(20000, 12, 10, 60, 0),
		 	(20000, 12, 10, 65, 0),
		 	(20000, 12, 10, 70, 0),
		 	(20000, 12, 10, 75, 0),
		 	(20000, 12, 10, 80, 0),
		 	(23222, 1, 96, 0, 0),
		 	(23222, 12, 9, 56, 0)],
	'M':[	(340, 48, 110, 53, 340),
		 	(345, 48, 110, 46, 340),
		 	(350, 48, 110, 38, 340),
		 	(360, 30, 120, 96, 341),
		 	(525, 28, 120, 53, 0),
		 	(530, 28, 120, 43, 0),
		 	(535, 28, 120, 33, 0),
		 	(604, 12, 12, 148, 0),
		 	(614, 18, 18, 115, 0) ] }

cept_systems = {'Mars E-1 Config 1' : [	[	535,	28,	120,	33,	0. ] , # 29988 satellites
			[	530,	28,	120,	43,		0 ] ,
			[	525,	28,	120,	53,		0 ] ,
			[	360,	30,	120,	96.9,	0 ] ,
			[	350,	48,	110,	38,		0 ] ,
			[	345,	48,	110,	46,		0 ] ,
			[	340,	48,	110,	53,		0 ] ,
			[	604,	12,	12,	148,		0 ] ,
			[	614,	18,	18,	115.7,		0 ] ] }


def constants ( sel = None, constants_ = constants_solar_system  ) :
    if sel is None :
        return ( constants_ )
    else :
        return ( constants_[sel] )

AU     = constants('AU')
G      = constants('G')
d2s    = 24*60*60 # days to secs

class Celestial( object ) :
    def __init__( self ) :
        self.atmosphere_            = None
        self.mass_                  = None
        self.radius_                = None
        self.surface_temperature_   = None
        self.composition_           = None
        self.name_                  = None
#
# TOPOLOGY INFORMATION
class Starsystem ( object ) :
    def __init__( self , constants ) :
        self.name_              = None
        self.components_        = None
        self.celestial_bodies_  = None
        self.celestial_types_   = None
        self.celestial_names_   = None
        self.indices_           = dict()
        self.constants_         = constants
        self.Ncurrent_          = None
        self.t_                 = None
        self.s_                 = None
        #
        # Phase space
        self.r_ = None
        self.v_ = None
        self.m_ = None

    def planets( self ) :
        if not self.celestial_types_ is None :
            plnt_idx = np.where( self.celestial_types_ == 'Planet' )
            return self.celestial_names_[plnt_idx],plnt_idx

    def get_particle_types( self ) :
        return ( self.celestial_types_ )

    def make_arrays( self , xp = np ):
        if self.r_ is None or self.v_ is None or self.m_ is None :
            print('Warning: Could not retrieve phase space')
        else :
            self.r_ = xp.asarray(self.r_)
            self.v_ = xp.asarray(self.v_)
            self.m_ = xp.asarray(self.m_)
            self.celestial_names_ = xp.asarray(self.celestial_names_)

    def assign_from_dict( self , systemdictionary , xp=np ) :
        i = 0
        bInitVelocities = False
        vs_ = None
        systemitems = list(systemdictionary.items())
        for item in systemitems :
            if len(item[1]) != 5 :
                print( "Error in starsystem data format" )
                print( "       Assumes : Distance, Velocity, Mass, Radius, Type" )
                exit(1)

            if self.celestial_names_ is None :
                self.celestial_names_ = xp.asarray( [ item[0] ] ) 
            else :
                self.celestial_names_ = xp.hstack( [self.celestial_names_ , item[0]] )
            self.indices_[item[0]] = i
            i = i+1

            bChecked = len(item[1][0])==3 if isinstance(item[1][0], (str, list, tuple) ) else False
            if self.r_ is None :
                if bChecked :
                    rs_ = item[1][0]
                else :
                    rs_ = [item[1][0],0,0]
                # Keep the phase-space invariant even for a one-body system:
                # positions are always (N, 3), never a bare (3,) vector.
                self.r_ = xp.asarray(rs_).reshape(1, 3)
            else :
                if bChecked :
                    rs_ = item[1][0]
                else :
                    rs_ = [item[1][0],0,0]
                self.r_ = xp.vstack([self.r_, rs_ ])  

            if self.s_ is None :
                self.s_ = xp.asarray([ item[1][3] ])
            else :
                self.s_ = xp.hstack( [self.s_, item[1][3]] )

            if not item[1][1] is None :
                bChecked = len(item[1][1])==3 if isinstance(item[1][1], (str, list, tuple) ) else False
                if bChecked :
                    vn_ = xp.asarray( item[1][1] )
                else :
                    vn_ = xp.asarray( [0,item[1][1],0] )
            else :
                if bInitVelocities == False :
                    print('A velocity value was missing will set all based on guess')
                bInitVelocities = True

            if not bInitVelocities :
                if vs_ is None :
                    # Match the position array shape for single-body systems.
                    vs_ = xp.asarray(vn_).reshape(1, 3)
                else :
                    vs_ = xp.vstack([ vs_ , vn_ ])

            if self.m_ is None :
                self.m_ = xp.asarray([ item[1][2] ])
            else :
                self.m_ = xp.hstack( [self.m_, item[1][2]] )

            if self.celestial_types_ is None :
                self.celestial_types_ = [ item[1][4] ]
            else :
                self.celestial_types_ .append( item[1][4] )
            self.Ncurrent_ = len(self.m_)
        
        if bInitVelocities :
            print('Intial velocities not supplied, setting with orbit guess')
            self.guess_initial_velocities( systemitems ,xp=xp )
        else :
            self.v_ = vs_
        self.make_arrays(xp)

    def guess_initial_velocities(self, items, xp=np):
        N = len(items)
        v = np.zeros((N, 3))

        # Identify Sun
        idx_sun = None
        Nstars = 0
        for i, obi in enumerate(items):
            if obi[1][4] == celestial_types['Star']:
                idx_sun = i
                Nstars+=1
        if Nstars != 1 :
            print(f'Guess not taking {Nstars} into account (assumes 1)')
        M_sun = items[idx_sun][1][2]

        # First pass: planets orbit Sun
        for i, obi in enumerate(items):
            r = obi[1][0]
            m = obi[1][2]
            typ = obi[1][4]
            if typ == celestial_types['Star']:
                continue
            if typ == celestial_types['Planet']:
                v_mag = np.sqrt(G * M_sun / r)
                v[i,1] = v_mag

        # Second pass: Moons orbiting Planets
        for i, obi in enumerate(items):
            typ = obi[1][4]
            if typ != celestial_types['Moon']:
                 continue

            # find Planet with Moon
            for j, obj in enumerate(items):
                if obj[1][4] == celestial_types['Planet'] and obj[0] in obi[0]:
                    idx_planet = j
                    break

            M_planet = items[idx_planet][1][2]
            r_planet = items[idx_planet][1][0]
            r_moon = obi[1][0]
            d = r_moon - r_planet
            v_rel = np.sqrt(G * M_planet / d)

            # Moon velocity = Earth's velocity + relative orbital velocity
            v[i,1] = v[idx_planet,1] + v_rel

        # Barycentric correction (important)
        total_momentum = np.sum(
            [items[i][1][2] * v[i] for i in range(N)],
            axis=0
        )
        total_mass = sum(items[i][1][2] for i in range(N))
        v -= total_momentum / total_mass

        self.v_ = xp.asarray(v)

    def create_name_index(self,name):
        if self.celestial_names_ is None :
            print('error: must specify celestial_names_')
            return
        idx_ = np.where(self.celestial_names_==name)[0]
        if not len(idx_) > 0 :
            print('Error:', name ,'not in names' , idx_ );
            exit(1)
        if self.indices_ is None :
            self.indices_ = dict()                 
            self.indices_[name] = idx_ 
        elif not name in self.indices_ :
            self.indices_[name] = idx_
        return idx_

    def phase_space(self, name=None):
        if self.r_ is None or self.v_ is None or self.m_ is None :
            print('Warning: Could not retrieve phase space')
            return None
        elif name is None :
            return self.r_, self.v_, self.m_
        else :
            idx_ = None
            if not self.indices_ is None :
                if name in self.indices_ :
                    idx_ = self.indices_[name]
            if idx_ is None :
                idx_ = self.create_name_index( name )
            return self.r_[idx_], self.v_[idx_], self.m_[idx_]

    def apply_barycentric_motion_correction(self) :
        P = np.sum(self.m_[:,None] * self.v_, axis=0)
        self.v_ -= P / np.sum(self.m_)

    def phase_state(self):
        return self.r_, self.v_, self.m_, self.celestial_types_, self.celestial_names_

    def add_particles(self , r_new, v_new, m_new, types_new , names_new ):
        self.r_ = np.vstack( [self.r_ , r_new] )
        self.v_ = np.vstack( [self.v_ , v_new] )
        self.m_ = np.hstack( [self.m_ , m_new] )
        self.celestial_types_ = np.hstack( [self.celestial_types_, types_new] )
        self.celestial_names_ = np.hstack( [self.celestial_names_, names_new] )
        if self.indices_ is None :
            self.indices_ = dict()
        for i,name in zip( range(self.Ncurrent_ , len(m_new) + self.Ncurrent_ ),
                            names_new ):
            self.indices_[name] = i
        self.Ncurrent_ = len( self.m_ )
        
    def celestial_types(self):
        return self.celestial_types_

    def constants( self , sel = None ) :
        if sel is None :
            return ( self.constants_ )
        else :
            return ( self.constants_[sel] )

    def find_indices_of( self, partial_name ):
        return ( np.where( strings_find( self.celestial_names_ , partial_name ) == 0 )[0] )


class TLESatellites ( object ) :
    def __init__( self , tle_file_name=None , planet=None ,xp=np , tag='LEO' ) :
        self.components_    = None
        self.tle_file_name_ = tle_file_name
        self.planet_        = planet
        self.r_ = None
        self.v_ = None
        self.m_ = None
        self.tag_ = tag
        self.names_ = None
        self.types_ = None
        self.assign()
        self.generate_nametypes()
        self.make_arrays(xp)
        self.idx_satellites_global_ = None
        self.idx_planet_global_ = None

    def satellite_masses(self, N, default=1000.0) :
        return np.full(N, default) #.reshape(-1,1)

    def generate_nametypes(self, head=None, xp=np ):
        if head is None :
            head = self.tag_
        self.names_ = []
        self.types_ = []
        for i in range(len(self.m_)):
            self.names_.append( head+str(i) )
            self.types_.append( celestial_types['Satellit'] )
        self.types_ = xp.asarray(self.types_)
        self.names_ = xp.asarray(self.names_) #.reshape(-1,1)

    def assign(self , date = [2025,1,1] ):
        if not self.tle_file_name_ is None :
            from datetime import datetime
            from .iotools import read_tles, tles_to_states
            #
            epoch = datetime( *date )
            sats				= read_tles( self.tle_file_name_ )
            r_sat, v_sat, names	= tles_to_states(sats, epoch)
            m_sat   = self.satellite_masses(len(r_sat))
            self.r_ = r_sat
            self.v_ = v_sat
            self.m_ = m_sat
        else:
            print ( 'error: you need to specify .set_tle(tle_file_name)')

    def add_planet_dependency(self, name, r_planet, v_planet ):
        self.r_ += r_planet
        self.v_ += v_planet
        if self.planet_ is None :
            self.planet_ = name
        elif not self.planet_ == name :
            print ( 'error: planet missmatch', name, self.planet_ )
        
    def set_tle(self,tle_file_name):
        self.tle_file_name_ = tle_file_name

    def make_arrays( self , xp = np ):
        if self.r_ is None or self.v_ is None or self.m_ is None :
            print('Warning: Could not retrieve phase space')
        else :
            self.r_ = xp.asarray(self.r_)
            self.v_ = xp.asarray(self.v_)
            self.m_ = xp.asarray(self.m_)

    def phase_space(self):
        if self.r_ is None or self.v_ is None or self.m_ is None :
            print('Warning: Could not retrieve phase space')
            return None
        else :
            return self.r_, self.v_, self.m_

    def phase_state(self):
        return self.r_, self.v_, self.m_, self.types_, self.names_

    def block_indices(self,Ncurrent):
        Nsat			= len(self.m_)
        idx_leo			= np.array(range( Ncurrent, Ncurrent+Nsat ))
        self.idx_satellites_global_ = idx_leo
        return idx_leo
    
    def set_global_planet_index(self, idx_planet) :
        self.idx_planet_global_ = idx_planet
        
    def get_index_pairs(self) :
        return ( self.idx_planet_global_ , self.idx_satellites_global_ )



class DictSatellites ( object ) :
    def __init__( self , data_dict=None , planet=None , xp=np , tag='LEO',
                 R_PLANET  = constants_solar_system['Earth-R']  ,
                 MU_PLANET = constants_solar_system['Earth-MU'] ) :
        self.components_    = None
        self.data_dict_     = data_dict
        self.planet_        = planet
        self.R_PLANET_      = R_PLANET
        self.MU_PLANET_     = MU_PLANET
        self.r_             = None
        self.v_             = None
        self.m_             = None
        self.tag_           = tag
        self.names_         = []
        self.types_         = []
        self.idx_satellites_global_ = None
        self.idx_planet_global_     = None
        self.assign()
        self.make_arrays(xp)

    def rot1(self,angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s,  c]
        ])

    def rot3(self,angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [ c, -s, 0],
            [ s,  c, 0],
            [ 0,  0, 1]
        ])

    def generate_constellation_state(self, system=None ):
        """
        system: list of tuples
        (height_km, n_planes, sats_per_plane, inclination_deg, raan0_deg)

        returns:
        positions : (N,3)
        velocities: (N,3)
        """

        positions = []
        velocities = []

        for (h_km, n_planes, n_sat, inc_deg, raan0_deg) in system:

            r = self.R_PLANET_ + h_km * 1e3
            v = np.sqrt(self.MU_PLANET_ / r)

            inc = np.deg2rad(inc_deg)
            raan0 = np.deg2rad(raan0_deg)

            for p in range(n_planes):

                raan = raan0 + 2*np.pi * p / n_planes
                R = self.rot3(raan) @ self.rot1(inc)

                for s in range(n_sat):

                    f = 2*np.pi * s / n_sat

                    # orbital plane
                    r_pqw = np.array([
                        r*np.cos(f),
                        r*np.sin(f),
                        0.0
                    ])

                    v_pqw = np.array([
                        -v*np.sin(f),
                        v*np.cos(f),
                        0.0
                    ])

                    r_eci = R @ r_pqw
                    v_eci = R @ v_pqw

                    positions.append(r_eci)
                    velocities.append(v_eci)

        return np.array(positions), np.array(velocities)


    def satellite_masses(self, N, default=1000.0) :
        return np.full(N, default) #.reshape(-1,1)

    def assign( self ):
        for item in self.data_dict_.items() :
            r_sat, v_sat    = self.generate_constellation_state( system=item[1] )
            m_sat           = self.satellite_masses(len(r_sat))

            for i in range(len(m_sat)):
                self.names_.append( item[0]+str(i) )
                self.types_.append( celestial_types['Satellit'] )

            if self.r_ is None :
                self.r_ = r_sat
                self.v_ = v_sat
                self.m_ = m_sat
            else :
                self.r_ = np.concat((self.r_,r_sat))
                self.v_ = np.concat((self.v_,v_sat))
                self.m_ = np.concat((self.m_,m_sat))


    def add_planet_dependency(self, name, r_planet, v_planet ):
        self.r_ += r_planet
        self.v_ += v_planet
        if self.planet_ is None :
            self.planet_ = name
        elif not self.planet_ == name :
            print ( 'error: planet missmatch', name, self.planet_ )

    def make_arrays( self , xp = np ):
        if self.r_ is None or self.v_ is None or self.m_ is None :
            print('Warning: Could not retrieve phase space')
        else :
            self.r_ = xp.asarray(self.r_)
            self.v_ = xp.asarray(self.v_)
            self.m_ = xp.asarray(self.m_)
            self.names_ = xp.asarray(self.names_)
            self.types_ = xp.asarray(self.types_)

    def phase_space(self):
        if self.r_ is None or self.v_ is None or self.m_ is None :
            print('Warning: Could not retrieve phase space')
            return None
        else :
            return self.r_, self.v_, self.m_

    def phase_state(self):
        return self.r_, self.v_, self.m_, self.types_, self.names_

    def block_indices(self,Ncurrent):
        Nsat			= len(self.m_)
        idx_leo			= np.array(range( Ncurrent, Ncurrent+Nsat ))
        self.idx_satellites_global_ = idx_leo
        return idx_leo

    def set_global_planet_index(self, idx_planet) :
        self.idx_planet_global_ = idx_planet

    def get_index_pairs(self) :
        return ( self.idx_planet_global_ , self.idx_satellites_global_ )


class InteractionLedger ( object ) :
    def __init__( self , mass_rule = 'max' , mass_epsilon=1E-12 ) :
        self.components_    = None
        self.index_         = None
        self.mass_epsilon_  = mass_epsilon
        self.phase_space_   = None
        self.m_dom_         = None
        self.massive_mask_  = None
        self.mass_rule_     = mass_rule
        self.idx_massive_   = None
        self.idx_light_     = None
        self.tle_pairs_     = None
    
    def set_phase_space ( self , phase_space ) :
        self.phase_space_ = phase_space
        self.build_massive_mask()
        self.set_mass_partition()
    
    def interaction_rules(self) :
        return ( [self.mass_rule_,self.mass_epsilon_] )

    def build_massive_mask(self, m=None, M_dom=None, epsilon = None ):
        if epsilon is None :
            epsilon = self.mass_epsilon_
        if M_dom is None :
            M_dom   = self.m_dom_
            if M_dom is None :
                M_dom = self.set_dominant_mass_scale()
        if m is None :
            m = self.phase_space_[2]
        self.massive_mask_ = (m / M_dom) > epsilon
    
    def retrieve_massive_mask(self):
        return ( self.massive_mask_ )
        
    def set_mass_partition( self ) :
        massive_mask = self.retrieve_massive_mask()
        self.idx_massive_  = xp.where( massive_mask)[0]
        self.idx_light_    = xp.where(~massive_mask)[0]
        
    def get_mass_partition( self ) :
        return self.idx_massive_, self.idx_light_
        
    def convert_partition_types(self,xp):
        self.idx_massive_   = xp.asarray(self.idx_massive_)
        self.idx_light_     = xp.asarray(self.idx_light_)
    
    def set_dominant_mass_scale(self,M_dom=None,mass_rule=None):
        if mass_rule is None :
            mass_rule = self.mass_rule_
        if M_dom is None :
            if mass_rule == 'max' :
                self.m_dom_ = xp.max(self.phase_space_[2])
            if mass_rule == 'mean' :
                self.m_dom_ = xp.mean(self.phase_space_[2])
            if 'mean' in mass_rule and 'std' in mass_rule :
                f_ = 1
                if '-' in mass_rule :
                    f_ = -1
                c_ = float( mass_rule.split('mean')[-1].split('std')[0].replace('+','').replace('-','').replace(' ','') )
                self.m_dom_ = xp.mean(self.phase_space_[2]) + c_ * f_ * xp.std(self.phase_space_[2])
            if mass_rule == 'min' :
                self.m_dom_ = xp.min(self.phase_space_[2])
        else:
            self.m_dom_ = M_dom
        return ( self.m_dom_ )
        
    def get_tle_pairs( self ):
        return ( self.tle_pairs_ )



from typing import NamedTuple

class StaticConfig(NamedTuple):
    # Neighbor system
    cell_size: float
    cutoff: float
    skin: float
    max_neighbors: int
    grid_capacity: int         # NEW: max particles per hash cell.

    # Algorithm structure
    has_satellites: bool
    use_collisions: bool

class DynamicParams(NamedTuple):
    # Physics
    G: float

    # Mass partitions
    idx_massive: jnp.ndarray
    idx_light: jnp.ndarray

    # Satellites
    satellite_indices: jnp.ndarray
    satellite_parent: jnp.ndarray
    has_satellites: bool

    # Parent gravity-field data. ``planet_J2`` remains the legacy scalar view.
    planet_indices: jnp.ndarray
    planet_J2: jnp.ndarray
    planet_R: jnp.ndarray
    planet_MU: jnp.ndarray

    # Collision
    restitution: float

    # Radii
    radii: jnp.ndarray

    # Masses (needed in step_fn)
    m: jnp.ndarray

    # Time
    dt: float

    # General zonal field.  Defaults preserve older positional/keyword
    # DynamicParams construction; the gravity kernel falls back to J2/+Z.
    planet_Jn: jnp.ndarray | None = None       # (parent, n=2..Nmax)
    planet_Jn_axis: jnp.ndarray | None = None  # (parent, 3), inertial frame

    # Optional cannonball solar-radiation-pressure model. Arrays are indexed
    # in the same order as satellite_indices; zero A/m disables an entry.
    srp_sun_index: jnp.ndarray | None = None
    srp_area_to_mass: jnp.ndarray | None = None  # m^2/kg
    srp_Cr: jnp.ndarray | None = None            # dimensionless
    srp_shadow_model: jnp.ndarray | None = None  # 0=none, 1=cylindrical


class SimStateNN(NamedTuple):
    r: jnp.ndarray
    v: jnp.ndarray
    a: jnp.ndarray
    neighbors: jnp.ndarray
    ref_positions: jnp.ndarray   # for Verlet skin

class SimState(NamedTuple):
    r: jnp.ndarray
    v: jnp.ndarray
    a: jnp.ndarray


solarsystem_notes = """https://www.jpl.nasa.gov/_edu/pdfs/scaless_reference.pdf"""
solarsystem_legacy = { # Distance, Radius, revolution time, mass, type
'Sun'      : [0        , 1391400e3*0.5, 0 , 1.989*10**30 , celestial_types['Star'] ] ,
'Mercury'  : [0.39*AU  , 4879e3*0.5   , 87.97 *d2s , 3.285e23 , celestial_types['Planet'] ] ,
'Venus'    : [0.72*AU  , 12104e3*0.5  , 224.7 *d2s , 4.867e24 , celestial_types['Planet'] ] ,
'Earth'    : [1*AU     , 12756e3*0.5  , 365.25*d2s , 5.972e24 , celestial_types['Planet'] ] ,
'EarthMoon': [AU + 384400e3, 3474e3*0.5, 29.5*d2s, 7.346*10**22 , celestial_types['Moon'] ] ,
'Mars'     : [1.52*AU  , 6792e3*0.5   , 687.00*d2s , 6.390e23 , celestial_types['Planet'] ] ,
'Jupiter'  : [5.20*AU  , 142984e3*0.5 , 4333.0*d2s , 1.898e27 , celestial_types['Planet'] ] ,
'Saturn'   : [9.54*AU  , 120536e3*0.5 , 10756 *d2s , 5.683e26 , celestial_types['Planet'] ] ,
'Uranus'   : [19.2*AU  , 51118e3*0.5  , 30687 *d2s , 8.681e25 , celestial_types['Planet'] ] ,
'Neptune'  : [30.06*AU , 49528e3*0.5  , 60190 *d2s , 1.024e26 , celestial_types['Planet'] ] }

solarsystem = { 
# Distance, Velocity, Mass, Radius, Type
'Sun'      : [0           , None, 1.989e30, 1391400e3*0.5 , celestial_types['Star']   ] ,
'Mercury'  : [0.39*AU     , None, 3.285e23,    4879e3*0.5 , celestial_types['Planet'] ] ,
'Venus'    : [0.72*AU     , None, 4.867e24,   12104e3*0.5 , celestial_types['Planet'] ] ,
'Earth'    : [1.0 *AU     , None, 5.972e24,   12756e3*0.5 , celestial_types['Planet'] ] ,
'EarthMoon': [149982269700, None, 7.346e22,   3474e3*0.5  , celestial_types['Moon']   ] ,
'Mars'     : [1.52*AU     , None, 6.390e23,   6792e3*0.5  , celestial_types['Planet'] ] ,
'Jupiter'  : [5.20*AU     , None, 1.898e27, 142984e3*0.5  , celestial_types['Planet'] ] ,
'Saturn'   : [9.54*AU     , None, 5.683e26, 120536e3*0.5  , celestial_types['Planet'] ] ,
'Uranus'   : [19.2*AU     , None, 8.681e25,  51118e3*0.5  , celestial_types['Planet'] ] ,
'Neptune'  : [30.06*AU    , None, 1.024e26,  49528e3*0.5  , celestial_types['Planet'] ] }
#
# AU and AU per DAY
rsolar = np.array([ [0,0,0]  ,
            [-0.25033210,-0.187321750,0],
            [ 0.01747780,-0.662421103,0],
            [-0.90919162, 0.35929260 ,0],
            [ 1.20301883, 0.72707130 ,0],
            [ 3.73307699, 3.05242482 ,0],
            [ 6.16443306, 6.36677540 ,0],
            [14.57964662,-12.36891079,0],
            [16.95491140,-22.88713989,0] ])

vsolar = np.array([ [0,0,0],
            [-0.024388  ,-0.01850225,0],
            [0.02008547 , 0.00083655,0],
            [-0.00708584,-0.01455634,0],
            [-0.007198  ,-0.015228  ,0],
            [-0.00712445, 0.01166307,0],
            [-0.00508654, 0.00549364,0],
            [-0.00442682, 0.00339406,0],
            [0.00264751 , 0.00248746,0],
            [0.00256865 , 0.00168183,0] ])

def build_run_system( solarsystem   ,
        constants_solar_system      ,
        satellite_topology = None ) :
    solsystem = Starsystem( constants_solar_system )
    solsystem .assign_from_dict( solarsystem )
    solsystem .satellites_object = []
    if not satellite_topology is None :
        for item in satellite_topology.items() :
            Ncurrent = len(solsystem.phase_space()[0])
            if 'str' in str(type(item[1])) :
                satellites = TLESatellites( tle_file_name = item[1] ,
                                planet = item[0] )
            elif 'dict' in str(type(item[1])) :
                satellites = DictSatellites( data_dict = item[1] ,
                                planet = item[0] )
            satellites.set_global_planet_index( solsystem.find_indices_of( item[0] )[0] )
            satellites.add_planet_dependency( item[0] , *solsystem.phase_space(name = item[0])[:2] )
            solsystem.add_particles( *satellites.phase_state() )
            satellites.block_indices(Ncurrent)
            solsystem.satellites_object.append( [item[0],satellites] )
    return solsystem


def build_run_system_ledger( run_system , run_parameters , constants = constants , xp=xp ) :
    # CREATION AND SETUP OF A LEDGER
    if not ( run_parameters['mass_epsilon'] is None and run_parameters['mass_rule'] is None ) :
        run_system.ledger = InteractionLedger( mass_rule = run_parameters['mass_rule'] ,
                    mass_epsilon = run_parameters['mass_epsilon'] )
    else :
        run_system.ledger = InteractionLedger()
    ledger = run_system.ledger
    ledger .constants = constants
    ledger .set_phase_space( run_system.phase_space() )
    ledger .satellites_objects = [ [sobj[0],*sobj[1].get_index_pairs()] for sobj in run_system.satellites_object ]
    ledger .convert_partition_types(xp)


def _build_srp_dynamic_parameters(base, run_parameters, dtype):
    """Resolve optional SRP settings into fixed-shape arrays before JIT.

    ``solar_radiation_pressure`` accepts enabled, area_to_mass_m2_per_kg,
    Cr and shadow_model (none/cylindrical). Scalars broadcast to all satellites;
    vectors must have one value per satellite, in satellite_indices order.
    """
    import numpy as np
    import jax.numpy as jnp

    cfg = run_parameters.get("solar_radiation_pressure", {}) or {}
    n = len(base["satellite_indices"])
    enabled = bool(cfg.get("enabled", False))
    sun_index = int(np.asarray(base.get("sun_index", -1)))
    if enabled and sun_index < 0:
        raise ValueError("SRP is enabled but no particle named 'Sun' exists")
    if enabled and cfg.get("area_to_mass_m2_per_kg") is None:
        raise ValueError(
            "SRP is enabled but area_to_mass_m2_per_kg was not supplied; "
            "provide a scalar or one value per satellite"
        )

    def per_satellite(value, default, label):
        arr = np.asarray(default if value is None else value, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.full((n,), float(arr), dtype=np.float64)
        if arr.shape != (n,):
            raise ValueError(f"SRP {label} must be a scalar or have shape ({n},)")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"SRP {label} must contain finite non-negative values")
        return jnp.asarray(arr if enabled else np.zeros(n), dtype=dtype)

    shadow = str(cfg.get("shadow_model", "none")).lower()
    if shadow not in ("none", "cylindrical"):
        raise ValueError("SRP shadow_model must be 'none' or 'cylindrical'")
    if enabled and shadow == "cylindrical" and n:
        parents = np.asarray(base["satellite_parent"], dtype=int)
        radii = np.asarray(base["planet_R"], dtype=float)
        if np.any(radii[parents] <= 0.0):
            raise ValueError(
                "Cylindrical SRP shadowing requires a positive reference radius "
                "for every satellite parent"
            )
    return {
        "srp_sun_index": jnp.asarray(sun_index, dtype=jnp.int32),
        "srp_area_to_mass": per_satellite(cfg.get("area_to_mass_m2_per_kg"), 0.0, "area_to_mass_m2_per_kg"),
        "srp_Cr": per_satellite(cfg.get("Cr"), 1.3, "Cr"),
        "srp_shadow_model": jnp.asarray(1 if shadow == "cylindrical" else 0, dtype=jnp.int32),
    }


def build_params(run_system, bUseJax=bUseJax ):
    """Build JAX-friendly arrays for the N-body and satellite gravity models.

    ``planet_Jn[p, n-2]`` stores the *unnormalised* zonal coefficient J_n
    for satellite parent p (column 0 is J2, column 1 is J3, etc.).  This uses
    the potential convention documented in ``builder._resolve_body_constants``;
    it must not be populated with fully-normalised Cbar_n0 coefficients without
    first converting them.  Missing degrees are zero-padded across parents.

    ``planet_Jn_axis`` contains each parent's zonal-gravity symmetry axis in
    the fixed simulation inertial frame. It defaults to the body's spin axis,
    but may be explicitly overridden as ``gravity_axis``. This makes the force law rotationally general,
    but does not yet propagate body attitude or spin-axis precession.
    """
    if bUseJax:
        import jax.numpy as xp
    else:
        import numpy as xp

    ledger = run_system.ledger
    flat_constants = ledger.constants()
    G = flat_constants['G']
    # Resolve the Sun once on the host. This is static topology, not a traced
    # Python lookup inside the force kernel. -1 means no Sun is present.
    _, _, _, _, particle_names = run_system.phase_state()
    sun_matches = [i for i, name in enumerate(particle_names) if str(name).lower() == 'sun']
    sun_index = int(sun_matches[0]) if sun_matches else -1

    idx_massive, idx_light = ledger.get_mass_partition()
    Nm = len(idx_massive)
    if Nm > 5e4:
        print('WARNING: Needs barnes-hut like treatment of massives')
    if Nm > 1e6:
        print('WARNING: Needs Fast Multipole Method (FMM) treatment of massives')
        print('WARNING: Needs aggregate effect field for light masses')

    idx_massive = xp.asarray(idx_massive, dtype=xp.int32)
    idx_light = xp.asarray(idx_light, dtype=xp.int32)

    satellite_indices = []
    satellite_parent = []
    planet_indices = []
    planet_R = []
    planet_MU = []
    planet_axes = []
    harmonic_maps = []

    for name, idx_planet, idx_satellites in ledger.satellites_objects:
        planet_indices.append(idx_planet)
        planet_R.append(flat_constants.get(name + '-R', 0.0))
        planet_MU.append(flat_constants.get(name + '-MU', 0.0))
        planet_axes.append(flat_constants.get(
            name + '-gravity_axis', flat_constants.get(name + '-spin_axis', [0.0, 0.0, 1.0])
        ))

        # Legacy systems may only provide ``Body-J2``.  Treat that as J2 and
        # set all higher degrees to zero; the new builder supplies the mapping.
        harmonics = flat_constants.get(
            name + '-zonal_harmonics',
            {2: flat_constants.get(name + '-J2', 0.0)},
        )
        harmonic_maps.append({int(n): float(value) for n, value in harmonics.items()})

        parent_slot = len(planet_indices) - 1
        for sidx in idx_satellites:
            satellite_indices.append(sidx)
            satellite_parent.append(parent_slot)

    max_degree = max(
        [max(harmonics.keys(), default=2) for harmonics in harmonic_maps] or [2]
    )
    # A row contains J2..Jmax.  Sparse or absent degrees are explicitly zero.
    planet_Jn_host = [
        [harmonics.get(degree, 0.0) for degree in range(2, max_degree + 1)]
        for harmonics in harmonic_maps
    ]
    planet_Jn_host = xp.asarray(planet_Jn_host, dtype=float).reshape((len(harmonic_maps), max_degree - 1))
    planet_axes_host = xp.asarray(planet_axes, dtype=float).reshape((len(planet_axes), 3))
    planet_J2 = planet_Jn_host[:, 0] if len(harmonic_maps) else xp.asarray([], dtype=float)

    params = {
        "G": xp.asarray(G),
        "Number of Massive": xp.asarray(Nm),
        "idx_massive": idx_massive,
        "idx_light": idx_light,
        "satellite_indices": xp.asarray(satellite_indices, dtype=xp.int32),
        "satellite_parent": xp.asarray(satellite_parent, dtype=xp.int32),
        "planet_indices": xp.asarray(planet_indices, dtype=xp.int32),
        "planet_J2": planet_J2,
        "planet_R": xp.asarray(planet_R, dtype=float),
        "planet_MU": xp.asarray(planet_MU, dtype=float),
        "planet_Jn": planet_Jn_host,
        "planet_Jn_axis": planet_axes_host,
        "sun_index": xp.asarray(sun_index, dtype=xp.int32),
    }
    return params


if __name__=='__main__' :
    print ( 'HERE' )
    solsystemet = Starsystem( constants_solar_system )
    solsystemet .assign_from_dict( solarsystem )
    print ( solsystemet.phase_space() )
    print ( solsystemet.celestial_types() )
    earth_satellites = TLESatellites( tle_file_name = "/home/rictjo/Downloads/local_tles_smaller.txt" ,
                                planet = 'Earth' )
    print ( *solsystemet.phase_space(name = 'Earth')[:2] )
    earth_satellites.add_planet_dependency( 'Earth' , *solsystemet.phase_space(name = 'Earth')[:2] )
    print ( earth_satellites.phase_space() )
    print ( earth_satellites.phase_state() )
    solsystemet.add_particles( *earth_satellites.phase_state() )
    print( solsystemet.phase_state() )
    what='LEO'
    print( what, solsystemet.find_indices_of( what ) )
