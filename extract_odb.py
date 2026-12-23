# -*- coding: utf-8 -*-
"""Read-only Abaqus ODB diagnostic exporter. Python 2.7 / 3 compatible.
Run: abaqus python extract_odb.py [--key-frames] [file1.odb file2.odb ...]
No arguments: all .odb files in the current directory, all saved frames.
"""
from __future__ import print_function
import argparse
import csv
import glob
import gzip
import math
import os
import re
import shutil
import sys
import tempfile
import traceback
import zipfile

PY2 = sys.version_info[0] == 2


def attr(obj, name, default=''):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def csv_file(folder, name, header):
    path = os.path.join(folder, name + '.csv.gz')
    if PY2:
        f = gzip.open(path, 'wb', compresslevel=3)
    else:
        f = gzip.open(path, 'wt', compresslevel=3, newline='', encoding='utf-8')
    w = csv.writer(f)
    w.writerow(header)
    return f, w


def numbers(value):
    # Abaqus raises an exception if the wrong precision member is accessed.
    try:
        d = value.data
    except Exception:
        d = value.dataDouble
    try:
        return tuple(float(x) for x in d)
    except TypeError:
        return (float(d),)


def point_key(v):
    inst = attr(v, 'instance', None)
    sec = attr(v, 'sectionPoint', None)
    return (attr(inst, 'name'), str(attr(v, 'position')),
            attr(v, 'nodeLabel'), attr(v, 'elementLabel'),
            attr(v, 'integrationPoint'), attr(sec, 'number'),
            attr(sec, 'description'), str(attr(v, 'face')))


def components(field, name, n):
    labels = tuple(attr(field, 'componentLabels', ()))
    if len(labels) == n:
        return labels
    if name == 'SDV':
        return tuple('SDV%d' % (i+1) for i in range(n))
    if n == 1:
        return (name,)
    return tuple('%s%d' % (name, i+1) for i in range(n))


NODE_NAMES = ['U1', 'U2', 'U3', 'U_MAG', 'NT11', 'NT12', 'NT14', 'POR', 'RF1', 'RF2', 'RF3']
SDV_NAMES = ['SDV%d' % i for i in range(1, 26)]
LOC = ['instance', 'position', 'node', 'element', 'ip', 'section_number', 'section_description', 'face']
FRAME = ['step', 'frame_index', 'increment', 'step_time', 'total_time']
CONTACT_PREFIX = ('CFORCE', 'CNORMF', 'CSHEARF', 'CSTRESS', 'CPRESS', 'CSHEAR', 'CDISP', 'COPEN', 'CSLIP', 'CSTATUS', 'CAREA', 'CFT', 'CMT', 'CST', 'CICPS', 'CICF')


def field_kind(name):
    base = name.split()[0].upper()
    if base in ('U', 'RF', 'NT', 'POR') or re.match(r'^NT\d+$', base):
        return 'node'
    if base == 'SDV' or re.match(r'^SDV\d+$', base):
        return 'sdv'
    if base in ('S', 'LE', 'E', 'PE', 'HFL', 'TEMP', 'RFL', 'NFORC', 'COORD') or base.startswith(CONTACT_PREFIX):
        return 'extra'
    return None


def export_one(path, folder, key_frames):
    from odbAccess import openOdb
    handles = []
    def writer(name, header):
        f, w = csv_file(folder, name, header)
        handles.append(f)
        return w
    odb = None
    try:
        nodes = writer('nodes', ['instance','node','x','y','z'])
        elems = writer('elements', ['instance','element','type','connectivity'])
        frames = writer('frames', FRAME + ['description','exported','fields'])
        nodal = writer('nodal', FRAME + LOC + NODE_NAMES)
        sdv = writer('sdv', FRAME + LOC + SDV_NAMES)
        extra = writer('extra_fields', FRAME + LOC + ['field','component','value'])
        summary = writer('summary', FRAME + ['instance','position','variable','count','nonfinite','min','max','mean','min_node','min_element','min_ip','max_node','max_element','max_ip'])
        history = writer('history', ['step','region','variable','step_time','total_time','value'])
        warnings = writer('warnings', ['step','frame_index','field','message'])
        odb = openOdb(path=os.path.abspath(path), readOnly=True)
        for inst_name in odb.rootAssembly.instances.keys():
            inst = odb.rootAssembly.instances[inst_name]
            for n in inst.nodes:
                xyz = list(n.coordinates) + ['','','']
                nodes.writerow([inst_name,n.label]+xyz[:3])
            for e in inst.elements:
                elems.writerow([inst_name,e.label,e.type,' '.join(str(i) for i in e.connectivity)])
        # Assembly-level reference nodes/elements, when present.
        for n in attr(odb.rootAssembly,'nodes',()):
            xyz = list(n.coordinates) + ['','','']
            nodes.writerow(['ASSEMBLY',n.label]+xyz[:3])
        for e in attr(odb.rootAssembly,'elements',()):
            elems.writerow(['ASSEMBLY',e.label,e.type,' '.join(str(i) for i in e.connectivity)])
        step_names = list(odb.steps.keys())
        for sn in step_names:
            step = odb.steps[sn]
            nf = len(step.frames)
            start = float(attr(step,'totalTime',0.0))
            selected = set(range(nf))
            if key_frames:
                selected = set(i for i in (0,1,nf-2,nf-1) if 0 <= i < nf)
            print('  %s: %d saved frames, extracting %d' % (sn,nf,len(selected)))
            sys.stdout.flush()
            for fi in range(nf):
                frame = step.frames[fi]
                ft = float(frame.frameValue)
                fr = [sn,fi,attr(frame,'incrementNumber'),ft,start+ft]
                keys = list(frame.fieldOutputs.keys())
                frames.writerow(fr+[attr(frame,'description'),int(fi in selected),';'.join(keys)])
                if fi not in selected:
                    continue
                nm, sm, stats = {}, {}, {}
                def record(key, label, val):
                    sk = (key[0],key[1],label)
                    st = stats.setdefault(sk,[0,0,0.0,None,None,None,None])
                    if math.isnan(val) or math.isinf(val):
                        st[1] += 1
                        return
                    st[0] += 1
                    st[2] += val
                    if st[3] is None or val < st[3]:
                        st[3],st[5] = val,key
                    if st[4] is None or val > st[4]:
                        st[4],st[6] = val,key
                # Keep independently labelled scalar fields after combined fields.
                keys.sort(key=lambda k: (0 if k in ('NT','SDV') else 1,k))
                for name in keys:
                    kind = field_kind(name)
                    if kind is None:
                        continue
                    field = frame.fieldOutputs[name]
                    base = name.split()[0].upper()
                    try:
                        for v in field.values:
                            key = point_key(v)
                            vals = numbers(v)
                            labs = components(field,base,len(vals))
                            for label,val in zip(labs,vals):
                                label = str(label)
                                if kind == 'node' and label in NODE_NAMES:
                                    nm.setdefault(key,{})[label] = val
                                elif kind == 'sdv' and label in SDV_NAMES:
                                    sm.setdefault(key,{})[label] = val
                                else:
                                    # Keep full contact field name, including surface pair.
                                    extra.writerow(fr+list(key)+[name,label,val])
                                record(key, label if kind != 'extra' else name+':'+label,val)
                            if base == 'U' and len(vals) >= 3:
                                mag = math.sqrt(sum(x*x for x in vals[:3]))
                                nm.setdefault(key,{})['U_MAG'] = mag
                                record(key,'U_MAG',mag)
                    except Exception as ex:
                        warnings.writerow([sn,fi,name,'FIELD READ ERROR: '+str(ex)])
                for key, data in nm.items():
                    nodal.writerow(fr+list(key)+[data.get(k,'') for k in NODE_NAMES])
                for key, data in sm.items():
                    sdv.writerow(fr+list(key)+[data.get(k,'') for k in SDV_NAMES])
                for sk,st in stats.items():
                    count,bad,total,mn,mx,mink,maxk = st
                    mink = mink or ('','','','','','','','')
                    maxk = maxk or ('','','','','','','','')
                    summary.writerow(fr+list(sk)+[count,bad,mn,mx,total/count if count else '',mink[2],mink[3],mink[4],maxk[2],maxk[3],maxk[4]])
                if fi in (0,1,nf-1) or (fi+1)%50 == 0:
                    print('    frame %d/%d, t=%g' % (fi+1,nf,ft))
                    sys.stdout.flush()
            # History output is separate from field frames, keep all saved samples.
            for rn in step.historyRegions.keys():
                region = step.historyRegions[rn]
                for hn in region.historyOutputs.keys():
                    try:
                        for t,y in region.historyOutputs[hn].data:
                            history.writerow([sn,rn,hn,t,start+t,y])
                    except Exception as ex:
                        warnings.writerow([sn,'',hn,'HISTORY READ ERROR: '+str(ex)])
    finally:
        if odb is not None:
            odb.close()
        for f in handles:
            f.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('odbs',nargs='*',help='ODB paths; default: all ODBs in current directory')
    p.add_argument('--key-frames',action='store_true',help='Export only first 2 and last 2 saved field frames of each step; all histories retained')
    p.add_argument('--output',default='ODB_diagnostics.zip',help='Output zip path')
    args = p.parse_args()
    paths = args.odbs or sorted(glob.glob('*.odb')+glob.glob('*.ODB'))
    paths = list(dict.fromkeys(os.path.abspath(p) for p in paths))
    if not paths:
        p.error('No .odb files found. Run in the ODB directory or pass explicit paths.')
    output = os.path.abspath(args.output)
    if os.path.exists(output):
        root, ext = os.path.splitext(output)
        i = 1
        while os.path.exists(root+'_%d'%i+ext):
            i += 1
        output = root+'_%d'%i+ext
    temp = tempfile.mkdtemp(prefix='odb_diag_')
    failures = 0
    try:
        with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            z.writestr('README.txt','Read-only ODB extraction. CSV files use gzip compression.\n'
                       'Blank values are unavailable, not zero. No extrapolation or averaging of SDV.\n'
                       'Frame times: step_time and total_time. Node/element labels are instance-specific.\n'
                       'SDV numbering follows the original ODB, not a presumed material convention.\n'
                       'extra_fields contains contact quantities, stress and other recorded fields.\n'
                       'warnings.csv.gz lists field/history read errors. frames.csv.gz lists available fields.\n'
                       'The exported frames are saved ODB frames, not all solver iterations.\n'
                       'Mode: %s\n' % ('key frames' if args.key_frames else 'all saved frames'))
            for i,path in enumerate(paths,1):
                name = '%02d_%s' % (i,os.path.splitext(os.path.basename(path))[0])
                folder = os.path.join(temp,str(i))
                os.mkdir(folder)
                print('Reading %s' % path)
                try:
                    export_one(path,folder,args.key_frames)
                    z.writestr(name+'/status.txt','OK\nSource: '+path+'\n')
                except Exception:
                    failures += 1
                    msg = traceback.format_exc()
                    z.writestr(name+'/status.txt','FAILED OR PARTIAL\nSource: '+path+'\n'+msg)
                    print(msg)
                for fn in sorted(os.listdir(folder)):
                    z.write(os.path.join(folder,fn),name+'/'+fn)
                shutil.rmtree(folder)
    finally:
        shutil.rmtree(temp)
    print('Output: %s' % output)
    print('ODB files: %d; failed/partial: %d' % (len(paths),failures))
    return 1 if failures else 0

if __name__ == '__main__':
    sys.exit(main())
