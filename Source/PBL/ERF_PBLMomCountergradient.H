#ifndef ERF_PBL_MOM_COUNTERGRADIENT_H_
#define ERF_PBL_MOM_COUNTERGRADIENT_H_

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

/**
 * Factor of the YSU momentum countergradient terms, WRF's brint (bl_ysu.F90, Hong et al. 2006):
 *
 *   brint = -15.9 u*^2 / wspd * w*^3 / w_s^4,   hgamu = brint u_1,   hgamv = brint v_1
 *
 * WRF takes wspd from the lowest level, as it does u_1 and v_1, so (u_1, v_1) / wspd is a
 * direction, never longer than 1. ERF's reference wind is another wind (at 10 m, possibly a time
 * or space average), which can pass through zero where the lowest level does not; the terms then
 * grew without bound. The speed used here is therefore at least that of (u_1, v_1).
 *
 * @param[in] ustar    friction velocity [m/s]
 * @param[in] wspd_ref wind speed at the reference height [m/s]
 * @param[in] u_1      x-velocity at the center of the lowest cell [m/s]
 * @param[in] v_1      y-velocity at the center of the lowest cell [m/s]
 * @param[in] wstar3   convective velocity scale cubed [m^3/s^3]
 * @param[in] wscale   mixed-layer velocity scale [m/s]
 * @return the factor [-]; divide by the PBL height for the countergradient [1/s per m/s]
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
ysu_mom_countergradient_factor (const amrex::Real ustar, const amrex::Real wspd_ref,
                                const amrex::Real u_1, const amrex::Real v_1,
                                const amrex::Real wstar3, const amrex::Real wscale)
{
    const amrex::Real wspd = amrex::max(wspd_ref, std::sqrt(u_1*u_1 + v_1*v_1),
                                        amrex::Real(1.0e-4));
    const amrex::Real wscale4 = amrex::max(wscale * wscale * wscale * wscale,
                                           amrex::Real(1.0e-10));
    return amrex::Real(-15.9) * ustar * ustar / wspd * wstar3 / wscale4;
}

#endif
