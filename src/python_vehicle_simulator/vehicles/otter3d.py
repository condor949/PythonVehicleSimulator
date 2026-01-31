#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
otter3d.py: 
    3-DOF horizontal-plane reduction of otter.py
    
    Class for the Maritime Robotics Otter USV in 3-DOF (surge, sway, yaw).
    The length of the USV is L = 2.0 m. The constructors are:

    otter3d()                                          
        Step inputs for propeller revolutions n1 and n2
        
    otter3d('headingAutopilot',psi_d,V_current,beta_current,tau_X)  
       Heading autopilot with options:
          psi_d: desired yaw angle (deg)
          V_current: current speed (m/s)
          beta_c: current direction (deg)
          tau_X: surge force, pilot input (N)
        
Methods:
    
[nu,u_actual] = dynamics(eta,nu,u_actual,u_control,sampleTime) returns 
    nu[k+1] and u_actual[k+1] using Euler's method. The control inputs are:

    u_control = [ n1 n2 ]' where 
        n1: propeller shaft speed, left (rad/s)
        n2: propeller shaft speed, right (rad/s)

u = headingAutopilot(eta,nu,sampleTime) 
    PID controller for automatic heading control based on pole placement.

u = stepInput(t) generates propeller step inputs.

[n1, n2] = controlAllocation(tau_X, tau_N)     
    Control allocation algorithm.
    
References: 
  T. I. Fossen (2021). Handbook of Marine Craft Hydrodynamics and Motion 
     Control. 2nd. Edition, Wiley. 
     URL: www.fossen.biz/wiley            

Author:     Derived from otter.py by Thor I. Fossen
"""
import math
import numpy as np
from lib.control import PIDpolePlacement
from lib.gnc import Smtrx, Hmtrx, Rzyx, m2c, crossFlowDrag, sat, ssa


# Class Vehicle
class otter3d:
    """
    otter3d()                                           Propeller step inputs
    otter3d('headingAutopilot',psi_d,V_c,beta_c,tau_X)  Heading autopilot
    
    Inputs:
        psi_d: desired heading angle (deg)
        V_c: current speed (m/s)
        beta_c: current direction (deg)
        tau_X: surge force, pilot input (N)
        k_Mr, k_Dr, k_nl: optional yaw tuning (default 1.0). Use tuned values
            (e.g. k_Mr=2.25, k_Dr=0.5, k_nl=0.5) to match constrained 6DOF yaw rate.
    """
    name = 'Otter USV 3-DOF (see \'otter3d.py\' for more details)'
    
    def __init__(
        self,
        controlSystem="stepInput",
        r=0,
        V_current=0,
        beta_current=0,
        tau_X=120,
        k_Mr=1.0,
        k_Dr=1.0,
        k_nl=1.0,
    ):
        # Constants
        D2R = math.pi / 180  # deg2rad
        self.g = 9.81  # acceleration of gravity (m/s^2)
        rho = 1026  # density of water (kg/m^3)

        # Set current speed and direction
        self.V_c = V_current
        self.beta_c = beta_current * D2R

        # Control system description
        if controlSystem == "headingAutopilot":
            self.controlDescription = (
                "Heading autopilot, psi_d = "
                + str(r)
                + " deg"
            )
        elif controlSystem == "stepInput":
            self.controlDescription = "Step inputs for n1 and n2"
        elif controlSystem == "customTestInput":
            self.controlDescription = "Custom test sequence: 0-30s off, 30-60s full ahead, 60-90s asymmetric, 90-100s off"
        else:
            self.controlDescription = str(controlSystem)

        self.ref = r
        self.controlMode = controlSystem
        self.tauX = tau_X  # surge force (N)

        # Initialize the Otter USV model
        self.T_n = 1.0  # propeller time constants (s)
        self.L = 2.0  # Length (m)
        self.B = 1.08  # beam (m)
        # For compatibility with mainLoop, use 6-DOF vectors but only populate 3-DOF components
        self.nu = np.array([0, 0, 0, 0, 0, 0], float)  # velocity vector [u, v, 0, 0, 0, r]
        self.u_actual = np.array([0, 0], float)  # propeller revolution states

        self.controls = [
            "Left propeller shaft speed (rad/s)",
            "Right propeller shaft speed (rad/s)"
        ]
        self.dimU = len(self.controls)

        # Vehicle parameters (same as otter.py)
        m = 55.0  # mass (kg)
        self.mp = 25.0  # Payload (kg)
        self.m_total = m + self.mp
        self.rp = np.array([0.05, 0, -0.35], float)  # location of payload (m)
        rg = np.array([0.2, 0, -0.2], float)  # CG for hull only (m)
        rg = (m * rg + self.mp * self.rp) / (m + self.mp)  # CG corrected for payload
        self.S_rg = Smtrx(rg)
        self.H_rg = Hmtrx(rg)
        self.S_rp = Smtrx(self.rp)

        R44 = 0.4 * self.B  # radii of gyration (m)
        R55 = 0.25 * self.L
        R66 = 0.25 * self.L
        T_yaw = 1.0  # time constant in yaw (s)
        Umax = 6 * 0.5144  # max forward speed (m/s)

        # Data for one pontoon
        self.B_pont = 0.25  # beam of one pontoon (m)
        y_pont = 0.395  # distance from centerline to waterline centroid (m)
        Cw_pont = 0.75  # waterline area coefficient (-)
        Cb_pont = 0.4  # block coefficient, computed from m = 55 kg

        # Inertia dyadic, volume displacement and draft
        nabla = (m + self.mp) / rho  # volume
        self.T = nabla / (2 * Cb_pont * self.B_pont * self.L)  # draft
        Ig_CG = m * np.diag(np.array([R44 ** 2, R55 ** 2, R66 ** 2]))
        self.Ig = Ig_CG - m * self.S_rg @ self.S_rg - self.mp * self.S_rp @ self.S_rp

        # Experimental propeller data including lever arms
        self.l1 = -y_pont  # lever arm, left propeller (m)
        self.l2 = y_pont  # lever arm, right propeller (m)
        self.k_pos = 0.02216 / 2  # Positive Bollard, one propeller
        self.k_neg = 0.01289 / 2  # Negative Bollard, one propeller
        self.n_max = math.sqrt((0.5 * 24.4 * self.g) / self.k_pos)  # max. prop. rev.
        self.n_min = -math.sqrt((0.5 * 13.6 * self.g) / self.k_neg)  # min. prop. rev.

        # Build 6-DOF MRB exactly like otter.py
        # MRB_CG = [ (m+mp) * I3  O3      (Fossen 2021, Chapter 3)
        #               O3       Ig ]
        MRB_CG = np.zeros((6, 6))
        MRB_CG[0:3, 0:3] = (m + self.mp) * np.identity(3)
        MRB_CG[3:6, 3:6] = self.Ig
        MRB_6 = self.H_rg.T @ MRB_CG @ self.H_rg

        # Hydrodynamic added mass (best practice) - same as otter.py
        Xudot = -0.1 * m
        Yvdot = -1.5 * m
        Zwdot = -1.0 * m
        Kpdot = -0.2 * self.Ig[0, 0]
        Mqdot = -0.8 * self.Ig[1, 1]
        Nrdot = -1.7 * self.Ig[2, 2]

        self.MA_6 = -np.diag([Xudot, Yvdot, Zwdot, Kpdot, Mqdot, Nrdot])

        # System mass matrix in 6-DOF
        M_6 = MRB_6 + self.MA_6

        # Reduce to 3-DOF by extracting indices [0, 1, 5] (u, v, r)
        self.M = M_6[np.ix_([0, 1, 5], [0, 1, 5])]
        self.Minv = np.linalg.inv(self.M)

        # Hydrostatic quantities (Fossen 2021, Chapter 4) - computed but not used in 3-DOF
        Aw_pont = Cw_pont * self.L * self.B_pont  # waterline area, one pontoon
        I_T = (
            2
            * (1 / 12)
            * self.L
            * self.B_pont ** 3
            * (6 * Cw_pont ** 3 / ((1 + Cw_pont) * (1 + 2 * Cw_pont)))
            + 2 * Aw_pont * y_pont ** 2
        )
        I_L = 0.8 * 2 * (1 / 12) * self.B_pont * self.L ** 3
        KB = (1 / 3) * (5 * self.T / 2 - 0.5 * nabla / (self.L * self.B_pont))
        BM_T = I_T / nabla  # BM values
        BM_L = I_L / nabla
        KM_T = KB + BM_T  # KM values
        KM_L = KB + BM_L
        KG = self.T - rg[2]
        GM_T = KM_T - KG  # GM values
        GM_L = KM_L - KG

        G33 = rho * self.g * (2 * Aw_pont)  # spring stiffness
        G44 = rho * self.g * nabla * GM_T
        G55 = rho * self.g * nabla * GM_L
        G_CF = np.diag([0, 0, G33, G44, G55, 0])  # spring stiff. matrix in CF
        LCF = -0.2
        H = Hmtrx(np.array([LCF, 0.0, 0.0]))  # transform G_CF from CF to CO
        self.G_6 = H.T @ G_CF @ H
        # In 3-DOF horizontal model, G_3D = 0 (no hydrostatic restoring in horizontal plane)
        self.G = np.zeros((3, 3))

        # Natural frequencies (for damping computation)
        w3 = math.sqrt(G33 / M_6[2, 2])
        w4 = math.sqrt(G44 / M_6[3, 3])
        w5 = math.sqrt(G55 / M_6[4, 4])

        # Linear damping terms (hydrodynamic derivatives) - same as otter.py
        Xu = -24.4 * self.g / Umax  # specified using the maximum speed
        Yv = 0
        Zw = -2 * 0.3 * w3 * M_6[2, 2]  # specified using relative damping
        Kp = -2 * 0.2 * w4 * M_6[3, 3]
        Mq = -2 * 0.4 * w5 * M_6[4, 4]
        Nr = -M_6[5, 5] / T_yaw  # specified by the time constant T_yaw

        self.D_6 = -np.diag([Xu, Yv, Zw, Kp, Mq, Nr])
        # Reduce to 3-DOF
        self.D = self.D_6[np.ix_([0, 1, 5], [0, 1, 5])]

        # Tuning coefficients for yaw calibration (default 1.0 = original behaviour)
        self.M_base = self.M.copy()
        self.D_base = self.D.copy()
        self.k_Mr = k_Mr   # yaw inertia scaling
        self.k_Dr = k_Dr   # linear yaw damping scaling
        self.k_nl = k_nl   # nonlinear yaw damping scaling
        self.apply_tuning()
        if (k_Mr, k_Dr, k_nl) != (1.0, 1.0, 1.0):
            self.name = "Otter USV 3-DOF (tuned) (see 'otter3d.py' for more details)"

        # Propeller configuration/input matrix
        B = self.k_pos * np.array([[1, 1], [-self.l1, -self.l2]])
        self.Binv = np.linalg.inv(B)

        # Heading autopilot
        self.e_int = 0  # integral state
        self.wn = 2.5   # PID pole placement
        self.zeta = 1

        # Reference model
        self.r_max = 10 * math.pi / 180  # maximum yaw rate
        self.psi_d = 0  # angle, angular rate and angular acc. states
        self.r_d = 0
        self.a_d = 0
        self.wn_d = 0.5  # desired natural frequency in yaw
        self.zeta_d = 1  # desired relative damping ratio

    def apply_tuning(self):
        """
        Rebuild 3-DOF mass/damping matrices using current tuning coefficients.
        Call after changing k_Mr or k_Dr.
        """
        self.M = self.M_base.copy()
        self.D = self.D_base.copy()
        self.M[2, 2] *= self.k_Mr
        self.D[2, 2] *= self.k_Dr
        self.Minv = np.linalg.inv(self.M)

    def dynamics(self, eta, nu, u_actual, u_control, sampleTime):
        """
        [nu,u_actual] = dynamics(eta,nu,u_actual,u_control,sampleTime) integrates
        the Otter USV 3-DOF equations of motion using Euler's method.
        Note: eta and nu are 6-DOF vectors for compatibility, but only 3-DOF components are used.
        """

        # Enforce 3-DOF constraints on eta (z, phi, theta must be 0)
        # This ensures constraints are maintained after attitudeEuler updates in mainLoop
        eta[2] = 0  # z
        eta[3] = 0  # phi (roll)
        eta[4] = 0  # theta (pitch)

        # Input vector
        n = np.array([u_actual[0], u_actual[1]])

        # Current velocities - same computation as otter.py
        psi = eta[5]  # yaw angle (using 6-DOF format)
        r = nu[5]  # yaw rate
        u_c = self.V_c * math.cos(self.beta_c - psi)  # current surge vel.
        v_c = self.V_c * math.sin(self.beta_c - psi)  # current sway vel.

        # Build 6-DOF current vectors (for consistency with otter.py)
        nu_c_6 = np.array([u_c, v_c, 0, 0, 0, 0], float)  # current velocity vector
        Dnu_c_6 = np.array([r * v_c, -r * u_c, 0, 0, 0, 0], float)  # derivative
        
        # Reduce to 3-DOF
        nu_c_3 = nu_c_6[[0, 1, 5]]  # [u_c, v_c, 0]
        Dnu_c_3 = Dnu_c_6[[0, 1, 5]]  # [r*v_c, -r*u_c, 0]

        # Build 6-DOF nu for matrix computations
        nu_6 = np.array([nu[0], nu[1], 0, 0, 0, nu[5]], float)  # [u, v, 0, 0, 0, r]
        nu_r_6 = nu_6 - nu_c_6  # relative velocity vector in 6-DOF
        nu_r_3 = nu_r_6[[0, 1, 5]]  # [u_r, v_r, r_r]

        # Rigid body and added mass Coriolis and centripetal matrices
        # Compute CRB in 6-DOF exactly like otter.py
        # CRB_CG = [ (m+mp) * Smtrx(nu2)          O3   (Fossen 2021, Chapter 6)
        #              O3                   -Smtrx(Ig*nu2)  ]
        CRB_CG = np.zeros((6, 6))
        CRB_CG[0:3, 0:3] = self.m_total * Smtrx(nu_6[3:6])
        CRB_CG[3:6, 3:6] = -Smtrx(np.matmul(self.Ig, nu_6[3:6]))
        CRB_6 = self.H_rg.T @ CRB_CG @ self.H_rg  # transform CRB from CG to CO

        # Compute CA in 6-DOF exactly like otter.py
        CA_6 = m2c(self.MA_6, nu_r_6)
        CA_6[5, 0] = 0  # assume that the Munk moment in yaw can be neglected
        CA_6[5, 1] = 0  # if nonzero, must be balanced by adding nonlinear damping
        CA_6[0, 5] = 0
        CA_6[1, 5] = 0

        C_6 = CRB_6 + CA_6
        # Reduce to 3-DOF
        C_3 = C_6[np.ix_([0, 1, 5], [0, 1, 5])]

        # Payload force and moment - computed but not used in 3-DOF horizontal model
        # (g_0 is mainly z/roll/pitch related, so omit in 3-DOF)
        g_0_3 = np.array([0, 0, 0], float)

        # Control forces and moments - with propeller revolution saturation
        thrust = np.zeros(2)
        for i in range(0, 2):

            n[i] = sat(n[i], self.n_min, self.n_max)  # saturation, physical limits

            if n[i] > 0:  # positive thrust
                thrust[i] = self.k_pos * n[i] * abs(n[i])
            else:  # negative thrust
                thrust[i] = self.k_neg * n[i] * abs(n[i])

        # Control forces and moments - same as otter.py
        tau_X = thrust[0] + thrust[1]
        tau_N = -self.l1 * thrust[0] - self.l2 * thrust[1]
        tau_3 = np.array([tau_X, 0, tau_N], float)

        # Hydrodynamic linear damping + nonlinear yaw damping
        # Compute in 6-DOF first (for consistency with otter.py)
        tau_damp_6 = -np.matmul(self.D_6, nu_r_6)
        tau_damp_6[5] = (
            tau_damp_6[5]
            - self.k_nl * 10 * self.D_6[5, 5] * abs(nu_r_6[5]) * nu_r_6[5]
        )
        
        # Reduce to 3-DOF
        tau_damp_3 = tau_damp_6[[0, 1, 5]]

        # Cross-flow drag - compute in 6-DOF, then reduce
        tau_crossflow_6 = crossFlowDrag(self.L, self.B_pont, self.T, nu_r_6)
        tau_crossflow_3 = tau_crossflow_6[[0, 1, 5]]

        # State derivatives (with dimension)
        sum_tau_3 = (
            tau_3
            + tau_damp_3
            + tau_crossflow_3
            - np.matmul(C_3, nu_r_3)
            + g_0_3  # g_0_3 = 0, but keep for consistency
        )

        nu_dot_3 = Dnu_c_3 + np.matmul(self.Minv, sum_tau_3)  # USV dynamics
        n_dot = (u_control - n) / self.T_n  # propeller dynamics

        # Forward Euler integration [k+1]
        n = n + sampleTime * n_dot
        
        # Update 3-DOF components in 6-DOF vector
        nu[0] = nu[0] + sampleTime * nu_dot_3[0]  # u
        nu[1] = nu[1] + sampleTime * nu_dot_3[1]  # v
        nu[5] = nu[5] + sampleTime * nu_dot_3[2]  # r
        # Keep w, p, q as 0 (3-DOF horizontal plane model)
        # These constraints ensure that attitudeEuler will maintain z, phi, theta at 0
        nu[2] = 0  # w (heave velocity)
        nu[3] = 0  # p (roll rate)
        nu[4] = 0  # q (pitch rate)

        u_actual = np.array(n, float)

        return nu, u_actual

    def controlAllocation(self, tau_X, tau_N):
        """
        [n1, n2] = controlAllocation(tau_X, tau_N)
        """
        tau = np.array([tau_X, tau_N])  # tau = B * u_alloc
        u_alloc = np.matmul(self.Binv, tau)  # u_alloc = inv(B) * tau

        # u_alloc = abs(n) * n --> n = sign(u_alloc) * sqrt(u_alloc)
        n1 = np.sign(u_alloc[0]) * math.sqrt(abs(u_alloc[0]))
        n2 = np.sign(u_alloc[1]) * math.sqrt(abs(u_alloc[1]))

        return n1, n2

    def headingAutopilot(self, eta, nu, sampleTime):
        """
        u = headingAutopilot(eta, nu, sampleTime) is a PID controller
        for automatic heading control based on pole placement.

        tau_N = (T/K) * a_d + (1/K) * rd
               - Kp * ( ssa( psi-psi_d ) + Td * (r - r_d) + (1/Ti) * z )
        
        Adapted for 3-DOF model where:
        - eta[5] is yaw angle (psi) in 6-DOF format
        - nu[5] is yaw rate (r) in 6-DOF format
        """
        psi = eta[5]  # yaw angle in 6-DOF format
        r = nu[5]  # yaw rate in 6-DOF format
        e_psi = ssa(psi - self.psi_d)  # yaw angle tracking error
        e_r = r - self.r_d  # yaw rate tracking error
        psi_ref = self.ref * math.pi / 180  # yaw angle setpoint

        wn = self.wn  # PID natural frequency
        zeta = self.zeta  # PID natural relative damping factor
        wn_d = self.wn_d  # reference model natural frequency
        zeta_d = self.zeta_d  # reference model relative damping factor

        # Moment of inertia in yaw including added mass (for 3-DOF)
        # This is the (5,5) element of the 6-DOF mass matrix reduced to 3-DOF
        m = 41.4  # moment of inertia in yaw including added mass
        T = 1
        K = T / m
        d = 1 / K
        k = 0

        # PID feedback controller with 3rd-order reference model
        tau_X = self.tauX

        [tau_N, self.e_int, self.psi_d, self.r_d, self.a_d] = PIDpolePlacement(
            self.e_int,
            e_psi,
            e_r,
            self.psi_d,
            self.r_d,
            self.a_d,
            m,
            d,
            k,
            wn_d,
            zeta_d,
            wn,
            zeta,
            psi_ref,
            self.r_max,
            sampleTime,
        )

        [n1, n2] = self.controlAllocation(tau_X, tau_N)
        u_control = np.array([n1, n2], float)

        return u_control

    def stepInput(self, t):
        """
        u = stepInput(t) generates propeller step inputs.
        """
        n1 = 100  # rad/s
        n2 = 80

        if t > 30 and t < 100:
            n1 = 80
            n2 = 120
        else:
            n1 = 0
            n2 = 0

        u_control = np.array([n1, n2], float)

        return u_control

    def customTestInput(self, t):
        """
        u = customTestInput(t) generates custom test sequence:
        - 0-30s: propellers off
        - 30-60s: both propellers full speed ahead (straight)
        - 60-90s: left propeller half speed, right full speed
        - 90-100s: propellers off
        """
        if t < 30:
            # 0-30s: propellers off
            n1 = 0
            n2 = 0
        elif t < 60:
            # 30-60s: both propellers full speed ahead (straight)
            n1 = 100  # rad/s
            n2 = 100  # rad/s
        elif t < 90:
            # 60-90s: left propeller half speed, right full speed
            n1 = 50   # rad/s (half speed)
            n2 = 100  # rad/s (full speed)
        else:
            # 90-100s: propellers off
            n1 = 0
            n2 = 0

        u_control = np.array([n1, n2], float)
        return u_control
