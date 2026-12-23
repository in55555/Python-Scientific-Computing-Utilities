# -*- coding: utf-8 -*-
"""Compact, read-only diagnostics for the Yuan ROH bending ODB.
Run: abaqus python extract_odb_damage.py bending_with_cure.odb
Compatible with Abaqus Python 2.7 and 3.x. No external packages needed.
All saved frames are summarized; only the last four BEND frames have
point-level damage data. No nodal extrapolation or averaging is performed.
"""
from __future__ import print_function
import argparse
import csv
import glob
import math
import os
import shutil
import sys
import tempfile
import traceback
import zipfile

PY2 = sys.version_info[0] == 2
LIMIT = 0.9999
FRAME = ['step', 'frame_index', 'increment', 'step_time', 'total_time']
POINT = ['instance', 'element', 'ip']
# Values as defined by Yuan_ROH_UEL_cppad.cpp, not the zero-stress decoy S.
SUMMARY = [10, 11, 12, 13, 32, 40, 41, 42, 43]
# All actual IP damage and marker values, only in the final few frames.
RAW = [10, 11, 12, 13, 40, 41, 42, 43]
# Extra stress/strain diagnostics, only at active/hotspot points.
DETAIL = list(range(1, 7)) + list(range(14, 32)) + [32] + list(range(34, 40))


def attr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def finite(x):
    return not (math.isnan(x) or math.isinf(x))


def numbers(v):
    try:
        d = v.data
    except Exception:
        d = v.dataDouble
    try:
        return tuple(float(x) for x in d)
    except TypeError:
        return (float(d),)


def instance_name(v):
    return attr(attr(v, 'instance'), 'name', '')


def point_key(v):
    return (instance_name(v), v.elementLabel, v.integrationPoint)


def csv_writer(folder, name, header, handles):
    path = os.path.join(folder, name + '.csv')
    f = open(path, 'wb') if PY2 else open(path, 'w', newline='', encoding='utf-8')
    handles.append(f)
    w = csv.writer(f)
    w.writerow(header)
    return w


def scalar_field(frame, idx):
    name = 'SDV%d' % idx
    fields = frame.fieldOutputs
    if name in fields.keys():
        return fields[name]
    # Some releases/ODB writers store a combined SDV field instead.
    if 'SDV' in fields.keys():
        combined = fields['SDV']
        labels = tuple(attr(combined, 'componentLabels', ()))
        if name in labels:
            return combined.getScalarField(componentLabel=name)
    raise KeyError('Missing ' + name)


def read_ip(frame, idx, ip_position):
    # Request stored integration-point data only; reject other positions.
    field = scalar_field(frame, idx).getSubset(position=ip_position)
    out = {}
    for v in field.values:
        if v.position != ip_position:
            continue
        k = point_key(v)
        if k in out:
            raise ValueError('Duplicate instance/element/IP key in SDV%d: %s' % (idx, k))
        val = numbers(v)
        if len(val) != 1:
            raise ValueError('SDV%d is not a scalar' % idx)
        out[k] = val[0]
    if not out:
        raise ValueError('No stored integration-point values for SDV%d' % idx)
    return out


def stats(data):
    count, bad, lo, hi, lo_key, hi_key = 0, 0, None, None, None, None
    for k, v in data.items():
        if not finite(v):
            bad += 1
            continue
        count += 1
        if lo is None or v < lo:
            lo, lo_key = v, k
        if hi is None or v > hi:
            hi, hi_key = v, k
    return count, bad, lo, hi, lo_key, hi_key


def find_node_set(odb, name):
    assembly = odb.rootAssembly
    target = name.upper()
    for region in [assembly] + list(assembly.instances.values()):
        sets = region.nodeSets
        for key in sets.keys():
            if key.upper() == target or key.upper().endswith('.' + target):
                return sets[key]
    return None


def nodal_metrics(frame, load_set, nodal_position):
    fields = frame.fieldOutputs
    u_max = None
    u3_min = None
    u3_max = None
    t_min = None
    t_max = None
    load_count = 0
    load_u3 = None
    load_rf3 = None
    if 'U' in fields.keys():
        u = fields['U'].getSubset(position=nodal_position)
        for v in u.values:
            a = numbers(v)
            if len(a) < 3 or not all(finite(x) for x in a[:3]):
                continue
            mag = math.sqrt(sum(x*x for x in a[:3]))
            u_max = mag if u_max is None else max(u_max, mag)
            u3_min = a[2] if u3_min is None else min(u3_min, a[2])
            u3_max = a[2] if u3_max is None else max(u3_max, a[2])
        if load_set is not None:
            vals = [numbers(v)[2] for v in u.getSubset(region=load_set).values]
            load_count = len(vals)
            if vals and all(finite(x) for x in vals):
                load_u3 = sum(vals) / len(vals)
    if 'RF' in fields.keys() and load_set is not None:
        vals = [numbers(v)[2] for v in fields['RF'].getSubset(position=nodal_position).getSubset(region=load_set).values]
        if vals and all(finite(x) for x in vals):
            load_rf3 = sum(vals)
    for name in ('NT11', 'NT'):
        if name in fields.keys():
            vals = [numbers(v)[0] for v in fields[name].getSubset(position=nodal_position).values]
            vals = [x for x in vals if finite(x)]
            if vals:
                t_min, t_max = min(vals), max(vals)
            break
    return [u_max, u3_min, u3_max, t_min, t_max, load_count, load_u3, load_rf3]


def write_summary(w, fr, idx, data, step_number, increment):
    count, bad, lo, hi, lo_key, hi_key = stats(data)
    positive = below = above = above_limit = mismatch = ''
    if idx in (11, 12, 13):
        positive = sum(finite(v) and v > 0.0 for v in data.values())
    if idx in (11, 12):
        below = sum(finite(v) and v < 0.0 for v in data.values())
        above = sum(finite(v) and v > 1.0 for v in data.values())
        # Tolerance only for comparison with the implementation-specific cap.
        above_limit = sum(finite(v) and v > LIMIT + 1.e-6 for v in data.values())
    if idx in (42, 43) and increment != 0:
        expected = step_number if idx == 42 else increment
        mismatch = sum(not finite(v) or abs(v-expected) > 1.e-6 for v in data.values())
    w.writerow(fr + ['SDV%d' % idx, len(data), count, bad, lo, hi,
                    positive, below, above, above_limit, mismatch]
               + list(lo_key or ('', '', '')) + list(hi_key or ('', '', '')))


def element_centers(odb, keys):
    # Only collect geometry for selected diagnostic elements; no mesh export.
    by_instance = {}
    for name, el, ip in keys:
        by_instance.setdefault(name, set()).add(el)
    result = {}
    for name, wanted in by_instance.items():
        inst = odb.rootAssembly.instances[name]
        elements = [e for e in inst.elements if e.label in wanted]
        needed = set(n for e in elements for n in e.connectivity)
        nodes = {n.label: n.coordinates for n in inst.nodes if n.label in needed}
        for e in elements:
            coords = [nodes[n] for n in e.connectivity if n in nodes]
            if coords and len(coords) == len(e.connectivity):
                result[(name, e.label)] = tuple(sum(x[i] for x in coords)/len(coords) for i in range(3))
    return result


def select_hotspots(data, count=40):
    # These are only for the extra stress/strain columns. Raw damages are
    # exported at EVERY stored integration point in the final detail frames.
    hot = set()
    for idx in (11, 12, 13, 40, 41):
        values = data.get(idx, {})
        valid = [(v, k) for k, v in values.items() if finite(v)]
        valid.sort(reverse=True)
        hot.update(k for v, k in valid[:count])
    # Include up to 40 out-of-range/nonfinite examples for each damage field.
    # All such points are still present in damage_points.csv and exact counts
    # are in summary.csv, even if there are thousands of them.
    for idx in (11, 12):
        bad = sorted(k for k,v in data.get(idx, {}).items() if not finite(v) or v < 0.0 or v > 1.0)
        hot.update(bad[:count])
    return hot


def export_odb(path, folder, detail_frames):
    from odbAccess import openOdb
    from abaqusConstants import INTEGRATION_POINT, NODAL
    odb = None
    handles = []
    def writer(name, header):
        return csv_writer(folder, name, header, handles)
    try:
        odb = openOdb(path=os.path.abspath(path), readOnly=True)
        summary = writer('summary', FRAME + ['variable','count','finite','nonfinite','min','max','positive_count',
                          'below_zero','above_one','above_code_limit','marker_mismatch']
                          + ['min_'+k for k in POINT] + ['max_'+k for k in POINT])
        curve = writer('frames', FRAME + ['max_U_magnitude','min_U3','max_U3','min_NT','max_NT',
                                         'loading_nodes','loading_mean_U3','loading_sum_RF3'])
        raw = writer('damage_points', FRAME + POINT + ['SDV%d'%i for i in RAW])
        critical = writer('hotspot_details', FRAME + POINT + ['element_mean_x','element_mean_y','element_mean_z']
                          + ['SDV%d'%i for i in RAW+DETAIL])
        warn = writer('warnings', FRAME + ['field','message'])
        load_set = find_node_set(odb, 'LOADING_LINE')
        if load_set is None:
            warn.writerow(['','','','','','LOADING_LINE','Node set not found; loading-line quantities left blank.'])
        failures = 0
        step_names = list(odb.steps.keys())
        if not step_names:
            raise ValueError('No analysis steps in ODB')
        detail_step = next((n for n in step_names if n.upper() == 'BEND'), step_names[-1])
        detail_cache = []
        hotspots = set()
        for step_number, sn in enumerate(step_names, 1):
            step = odb.steps[sn]
            start = float(attr(step, 'totalTime', 0.0))
            nf = len(step.frames)
            print('  %s: %d saved frames (all summarized)' % (sn, nf))
            sys.stdout.flush()
            for fi in range(nf):
                frame = step.frames[fi]
                ft = float(frame.frameValue)
                inc = frame.incrementNumber
                fr = [sn, fi, inc, ft, start+ft]
                data = {}
                for idx in SUMMARY:
                    try:
                        values = read_ip(frame, idx, INTEGRATION_POINT)
                        write_summary(summary, fr, idx, values, step_number, inc)
                        if sn == detail_step and fi >= max(0,nf-detail_frames) and idx in RAW:
                            data[idx] = values
                    except Exception as ex:
                        failures += 1
                        warn.writerow(fr+['SDV%d'%idx, str(ex)])
                try:
                    curve.writerow(fr+nodal_metrics(frame, load_set, NODAL))
                except Exception as ex:
                    failures += 1
                    warn.writerow(fr+['U/RF/NT', str(ex)])
                    curve.writerow(fr+['']*8)
                if sn == detail_step and fi >= max(0,nf-detail_frames):
                    # Retain all points (including zero-damage and invalid values).
                    all_keys = set(k for values in data.values() for k in values)
                    if any(set(values)!=all_keys for values in data.values()):
                        failures += 1
                        warn.writerow(fr+['RAW SDV','Integration-point sets differ among SDV fields.'])
                    for k in sorted(all_keys):
                        raw.writerow(fr+list(k)+[data.get(idx,{}).get(k,'') for idx in RAW])
                    hotspots.update(select_hotspots(data))
                    detail_cache.append((fr, frame, data))
                if fi == 0 or fi == nf-1 or (fi+1)%50 == 0:
                    print('    frame %d/%d, t=%g' % (fi+1, nf, ft))
                    sys.stdout.flush()
        centers = element_centers(odb, hotspots)
        # Same critical point keys across detailed frames, to see evolution.
        for fr, frame, data in detail_cache:
            extra = {}
            for idx in DETAIL:
                try:
                    vals = read_ip(frame, idx, INTEGRATION_POINT)
                    extra[idx] = {k:vals[k] for k in hotspots if k in vals}
                except Exception as ex:
                    failures += 1
                    warn.writerow(fr+['SDV%d'%idx, str(ex)])
            for k in sorted(hotspots):
                if not any(k in d for d in data.values()):
                    continue
                critical.writerow(fr+list(k)+list(centers.get(k[:2], ('','','')))
                                  +[data.get(i,{}).get(k,'') for i in RAW]
                                  +[extra.get(i,{}).get(k,'') for i in DETAIL])
        return failures
    finally:
        if odb is not None:
            odb.close()
        for f in handles:
            f.close()


def add_solver_tail(z, path, prefix):
    # A short final excerpt, not the whole solver log.
    from collections import deque
    base = os.path.splitext(path)[0]
    for ext in ('.msg', '.sta', '.log'):
        fpath = base+ext
        if os.path.isfile(fpath):
            with open(fpath,'rb') as f:
                tail = b''.join(deque(f, maxlen=120))
            z.writestr(prefix+'/solver_tail'+ext+'.txt', tail)


README = '''Compact Yuan ROH damage diagnostics (read-only ODB).
summary.csv: all saved frames; actual integration-point SDV extrema, counts,
out-of-range damage counts, and source step/increment marker mismatches.
frames.csv: all saved frames; only displacement/temperature extrema and
mean U3 / sum RF3 at LOADING_LINE (signed, not absolute).
damage_points.csv: every actual integration point in the last selected BEND
frames, with only the cure, damages, plastic strain, histories and markers.
hotspot_details.csv: same hotspot keys across those frames; up to 40 highest
points per damage/history/plastic variable per frame, plus up to 40 invalid
examples per damage field per frame. Includes phase stresses/strains and
approximate element centers (mean of node coordinates, not IP locations).
SDV1-6 macro stress; 10 cure; 11 fiber damage; 12 matrix damage; 13 equivalent
plastic strain; 14-19 fiber stress; 20-25 matrix stress; 26-31 plastic strain;
32 temperature; 34-39 matrix strain; 40-41 damage-history strains;
42-43 source step/increment. Decoy S is not exported (it is zero).
Physical damage bounds are [0,1]; implementation cap is 0.9999. All ranges
and counts use the recorded integration-point values, without extrapolation.
The final abort frame can repeat the last converged frame; inspect SDV42/43.
No nodal or mesh dumps, no full stress fields for each step, no full logs.
Blank values mean unavailable/not applicable (not zero). warnings.csv lists
read failures. A failed/partial extraction is explicitly marked in status.txt.
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('odbs', nargs='*', help='ODB path(s); default: all ODBs in current directory')
    p.add_argument('--detail-frames', type=int, default=4, help='Number of final BEND frames with raw damage IP data (default 4)')
    p.add_argument('--output', default='ODB_damage_diagnostics.zip', help='Output ZIP filename')
    args = p.parse_args()
    if args.detail_frames < 1:
        p.error('--detail-frames must be positive')
    paths = args.odbs or sorted(glob.glob('*.odb')+glob.glob('*.ODB'))
    paths = sorted(set(os.path.abspath(x) for x in paths))
    if not paths:
        p.error('No ODB found. Run in the ODB directory or specify its path.')
    output = os.path.abspath(args.output)
    if os.path.exists(output):
        root, ext = os.path.splitext(output)
        i = 1
        while os.path.exists(root+'_%d'%i+ext):
            i += 1
        output = root+'_%d'%i+ext
    tmp = tempfile.mkdtemp(prefix='odb_damage_')
    failures = 0
    try:
        with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            z.writestr('README.txt', README)
            for i,path in enumerate(paths,1):
                prefix = '%02d_%s' % (i, os.path.splitext(os.path.basename(path))[0])
                folder = os.path.join(tmp,str(i))
                os.mkdir(folder)
                print('Reading %s' % path)
                try:
                    errors = export_odb(path, folder, args.detail_frames)
                    if errors:
                        failures += 1
                    status = 'PARTIAL: %d read/consistency errors' % errors if errors else 'OK'
                    z.writestr(prefix+'/status.txt',status+'\n')
                except Exception:
                    failures += 1
                    msg = traceback.format_exc()
                    z.writestr(prefix+'/status.txt','FAILED OR PARTIAL\n'+msg)
                    print(msg)
                for name in sorted(os.listdir(folder)):
                    z.write(os.path.join(folder,name),prefix+'/'+name)
                add_solver_tail(z,path,prefix)
                shutil.rmtree(folder)
    finally:
        shutil.rmtree(tmp)
    print('Output: %s (%.2f MB)' % (output,os.path.getsize(output)/1048576.0))
    print('ODB files: %d; failed/partial: %d' % (len(paths),failures))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
