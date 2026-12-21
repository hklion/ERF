#ifndef ERF_NOAHMP_HELD_STRESS_H_
#define ERF_NOAHMP_HELD_STRESS_H_

#include <cmath>

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "ERF_Constants.H"

/**
 * The surface stress between two Noah-MP calls (NOAH_TIMESTEP larger than the ERF step).
 *
 * A stress held fixed between calls is a constant force: it does not stop the near-surface
 * wind at zero but drives it through zero and on, and the overshoot grows from call to call
 * once NOAH_TIMESTEP exceeds about twice the time the drag takes to stop the wind. Holding
 * the drag coefficient instead, and applying it to the current wind at every ERF step, gives
 * a stress that always opposes the wind.
 *
 * Noah-MP's stress is tau = -rho C_d max(|U|, 1 m/s) U (WindSpdRefHeight in its
 * AtmosForcingMod.F90), so the same floor on the wind speed is used in both directions here.
 */
namespace noahmp_held_stress
{

// Noah-MP's lower limit on the reference wind speed [m/s]
constexpr amrex::Real min_wind_speed = amrex::Real(1.0);

// Below this |U|^2 [m^2/s^2] a stress carries no information about the drag coefficient
constexpr amrex::Real min_wind_speed_sq = amrex::Real(1.0e-12);

struct Stress
{
    amrex::Real tau_ew;
    amrex::Real tau_ns;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real reference_wind_speed (amrex::Real u, amrex::Real v) noexcept
{
    // A local copy: amrex::max takes references, which CUDA cannot take of a namespace constant
    const amrex::Real floor = min_wind_speed;
    return amrex::max(std::sqrt(u*u + v*v), floor);
}

/**
 * Drag coefficient [-] of a kinematic stress [m^2/s^2] and the wind [m/s] it was computed
 * from. lsm_undefined where the stress is undefined or there was no wind to infer it from.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real drag_coefficient (amrex::Real tau_ew, amrex::Real tau_ns,
                              amrex::Real u, amrex::Real v) noexcept
{
    const amrex::Real speed_sq = u*u + v*v;
    if (!is_valid_lsm_value(tau_ew) || !is_valid_lsm_value(tau_ns) ||
        !(speed_sq > min_wind_speed_sq)) {
        return lsm_undefined;
    }
    // The part of the stress along the wind; never negative, so it cannot push the wind
    const amrex::Real along_wind = -(tau_ew*u + tau_ns*v);
    return amrex::max(along_wind / (reference_wind_speed(u,v) * speed_sq), amrex::Real(0.0));
}

/**
 * Kinematic stress [m^2/s^2] of a held drag coefficient on the current wind. Where there is
 * no valid coefficient the stress already in place is kept, including lsm_undefined.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Stress stress_on_wind (amrex::Real drag, amrex::Real u, amrex::Real v,
                       const Stress& present) noexcept
{
    if (!is_valid_lsm_value(drag)) { return present; }
    const amrex::Real drag_velocity = drag * reference_wind_speed(u,v);
    return {-drag_velocity*u, -drag_velocity*v};
}

} // namespace noahmp_held_stress

#endif
