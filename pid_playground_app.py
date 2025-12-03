import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# Closed-loop simulation
# ============================================================

def simulate_closed_loop(
    sp,
    Kp,
    Ki,
    Kd,
    num,
    den,
    disturbance_gain=0.0,
    disturbance_start=5.0,
    delay=0.0,
    duration=20.0,
    dt=0.01
):
    """
    Simulate a closed-loop PID control of a 2nd-order plant
    with a step disturbance and transport delay.

    Plant (in deviation variables):
        den2*y'' + den1*y' + den0*y = K_process * u_eff_delayed

    where:
        y      = PV - SP
        u_eff  = u + d(t)
        u_eff_delayed = u_eff(t - delay)
        K_process = num0   (we ignore num1, num2)

    Disturbance: step at disturbance_start
    Delay: implemented with discrete-time buffer
    """

    num2, num1, num0 = num
    den2, den1, den0 = den

    if den2 == 0:
        den2 = 1.0

    K_process = num0

    t = np.arange(0.0, duration, dt)

    # deviation variable states
    y = 0.0
    y_dot = 0.0

    # PID states
    integral = 0.0
    prev_error = 0.0

    # Delay buffer
    n_delay = int(round(delay / dt))
    if n_delay > 0:
        u_buffer = [0.0] * n_delay
    else:
        u_buffer = []

    pv_list = []
    sp_list = []

    for tk_ in t:
        pv = y + sp
        error = sp - pv

        # PID
        integral += error * dt
        derivative = (error - prev_error) / dt
        prev_error = error

        u = Kp * error + Ki * integral + Kd * derivative

        # Disturbance
        if tk_ >= disturbance_start:
            d = disturbance_gain
        else:
            d = 0.0

        u_eff = u + d

        # Apply delay
        if n_delay > 0:
            u_buffer.append(u_eff)
            u_eff_delayed = u_buffer.pop(0)
        else:
            u_eff_delayed = u_eff

        # Plant dynamics
        y_ddot = (K_process * u_eff_delayed - den1 * y_dot - den0 * y) / den2

        y_dot += y_ddot * dt
        y += y_dot * dt

        pv_list.append(y + sp)
        sp_list.append(sp)

    return t, np.array(sp_list), np.array(pv_list)


# ============================================================
# Streamlit app
# ============================================================

st.set_page_config(
    page_title="PID Tuning Playground",
    layout="wide"
)

st.title("PID Tuning Playground")
st.markdown(
    """
Interactive sandbox for playing with PID control, process dynamics, 
dead time, and disturbances.

**Tip:** Start with a simple second-order process and moderate PID gains, 
then increase the delay or disturbance to see how the loop behaves.
"""
)

# ---- Sidebar controls ----
st.sidebar.header("Setpoint & Disturbance")
sp = st.sidebar.number_input("Setpoint (SP)", value=1.0, step=0.1)
disturbance_gain = st.sidebar.number_input("Disturbance gain", value=0.0, step=0.1)
disturbance_time = st.sidebar.number_input("Disturbance start time [s]", value=6.0, step=0.5)

st.sidebar.header("PID Controller")
Kp = st.sidebar.number_input("Kp", value=1.0, step=0.1)
Ki = st.sidebar.number_input("Ki", value=0.1, step=0.05)
Kd = st.sidebar.number_input("Kd", value=0.0, step=0.05)

st.sidebar.header("Process model G(s)")
st.sidebar.markdown(r"$G(s) = \dfrac{num_2 s^2 + num_1 s + num_0}{den_2 s^2 + den_1 s + den_0}$")

col_num1, col_num2 = st.sidebar.columns(2)
with col_num1:
    num2 = st.number_input("num2", value=0.0)
    num1 = st.number_input("num1", value=0.0)
    num0 = st.number_input("num0 (gain)", value=1.0)
with col_num2:
    den2 = st.number_input("den2", value=1.0)
    den1 = st.number_input("den1", value=1.0)
    den0 = st.number_input("den0", value=1.0)

st.sidebar.header("Dynamics")
delay = st.sidebar.number_input("Transport delay [s]", value=0.0, min_value=0.0, step=0.1)
duration = st.sidebar.number_input("Simulation duration [s]", value=20.0, min_value=1.0, step=1.0)
dt = st.sidebar.number_input("Time step dt [s]", value=0.01, min_value=0.001, step=0.005, format="%.3f")

run_sim = st.sidebar.button("Run simulation")


# ---- Main panel ----
if run_sim:
    num = [num2, num1, num0]
    den = [den2, den1, den0]

    t, sp_curve, pv_curve = simulate_closed_loop(
        sp=sp,
        Kp=Kp,
        Ki=Ki,
        Kd=Kd,
        num=num,
        den=den,
        disturbance_gain=disturbance_gain,
        disturbance_start=disturbance_time,
        delay=delay,
        duration=duration,
        dt=dt
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, sp_curve, "--", label="Setpoint (SP)")
    ax.plot(t, pv_curve, label="Process Variable (PV)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Value")
    ax.set_title("Closed-loop Response")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)

    # simple metrics
    st.subheader("Quick metrics (rough)")
    steady_state = pv_curve[-1]
    overshoot = np.max(pv_curve) - sp
    error_final = sp - steady_state

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Final PV", f"{steady_state:.3f}")
    col_m2.metric("Overshoot", f"{overshoot:.3f}")
    col_m3.metric("Final error", f"{error_final:.3f}")
else:
    st.info("Set your parameters in the sidebar and click **Run simulation**.")


st.markdown("---")
st.markdown(
    """
**Designed by:** Zach Shidlovsky  
📧 Email: `zachshid@gmail.com`  
📞 Phone: `+972-52-4591913`  
🔗 LinkedIn: [linkedin.com/in/zach-shidlovsky](https://linkedin.com/in/zach-shidlovsky)
"""
)
