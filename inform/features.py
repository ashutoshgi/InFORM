"""Acquisition-time features and normalization copied from original G2B training logic."""
import numpy as np

DEFAULT_PERIODS_DAYS = [12.,24.,48.,96.,182.625,365.25,730.5,1461.]

def build_time_features(dates, periods_days=DEFAULT_PERIODS_DAYS):
    dates = np.asarray(dates, dtype="datetime64[D]")
    if len(dates) == 0: raise ValueError("Empty time axis")
    elapsed_days = (dates-dates[0]).astype("timedelta64[D]").astype(np.float64)
    delta_days = np.zeros(len(dates), dtype=np.float64)
    if len(dates)>1:
        delta_days[1:] = (dates[1:]-dates[:-1]).astype("timedelta64[D]").astype(np.float64)
    columns = [(elapsed_days/365.25).astype(np.float32), (delta_days/365.25).astype(np.float32)]
    names = ["elapsed_years", "delta_years"]
    for period in periods_days:
        phase = 2.0*np.pi*elapsed_days/float(period)
        columns.extend([np.sin(phase).astype(np.float32),np.cos(phase).astype(np.float32)])
        names.extend([f"sin_{period:g}d",f"cos_{period:g}d"])
    year_start = dates.astype("datetime64[Y]").astype("datetime64[D]")
    doy=(dates-year_start).astype("timedelta64[D]").astype(np.float64)
    annual_phase=2.0*np.pi*doy/365.25
    columns.extend([np.sin(annual_phase).astype(np.float32), np.cos(annual_phase).astype(np.float32)])
    names.extend(["calendar_annual_sin","calendar_annual_cos"])
    return np.column_stack(columns).astype(np.float32), names

def preprocess_displacement(raw, center, scale, clip_abs):
    """Process [point,time] raw LOS mm histories; missing values remain masked."""
    x=np.asarray(raw, dtype=np.float32).copy()
    if x.ndim != 2: raise ValueError("Expected [point,time] matrix")
    observed=np.isfinite(x)
    valid=observed.any(axis=1)
    first=np.argmax(observed,axis=1)
    ref=np.zeros(x.shape[0],dtype=np.float32)
    ref[valid]=x[np.arange(x.shape[0])[valid],first[valid]]
    x=np.where(observed,x-ref[:,None],x)
    if not np.isfinite(scale) or scale <= 0: raise ValueError("Invalid scale")
    x=(x-float(center))/float(scale)
    if clip_abs is not None and float(clip_abs)>0: x=np.clip(x,-float(clip_abs),float(clip_abs))
    x[~observed]=0.0
    return x.astype(np.float32), observed
