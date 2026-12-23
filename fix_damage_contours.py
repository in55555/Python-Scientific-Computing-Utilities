# -*- coding: utf-8 -*-
"""Create bounded display fields and exact element damage maxima in an ODB copy.

Abaqus 2022 (Python 2.7) and newer Python versions.
Run: abaqus python fix_damage_contours.py bending_with_cure_viscous.odb
The source ODB is never modified. All saved frames are processed.
"""
from __future__ import print_function
import argparse
import math
import os
import shutil
import sys
from collections import defaultdict


def scalar(value):
    try:
        data = value.data
    except Exception:
        data = value.dataDouble
    try:
        return float(data)
    except (TypeError, ValueError):
        return float(data[0])


def field_for(frame, name):
    fields = frame.fieldOutputs
    if name in fields:
        return fields[name]
    if 'SDV' in fields:
        combined = fields['SDV']
        if name in combined.componentLabels:
            return combined.getScalarField(componentLabel=name)
    return None


def prepare_damage(field, integration_point, element_nodal, read_only):
    # Raw integration point ranges and maxima, independently for each element.
    bounds = {}
    points = set()
    for v in field.getSubset(position=integration_point, readOnly=read_only).values:
        inst = v.instance.name
        key = (inst, v.elementLabel)
        point = key + (v.integrationPoint,)
        if point in points:
            raise ValueError('Duplicate integration point: %s' % str(point))
        points.add(point)
        d = scalar(v)
        if math.isnan(d) or math.isinf(d) or d < 0.0 or d > 1.0:
            raise ValueError('Actual integration point damage outside [0,1]: '
                             '%s, IP %d, d=%g' % (str(key), v.integrationPoint, d))
        if key in bounds:
            low, high = bounds[key]
            bounds[key] = (min(low, d), max(high, d))
        else:
            bounds[key] = (d, d)
    if not bounds:
        return {}, {}, (0, 0), 0

    # Limit only the extrapolated values, using each element's own raw range.
    # Average bounded contributions to form a separate, continuous nodal field.
    contributions = defaultdict(list)
    seen = set()
    represented = set()
    limited_count = 0
    for v in field.getSubset(position=element_nodal, readOnly=read_only).values:
        inst = v.instance.name
        key = (inst, v.elementLabel)
        if key not in bounds:
            raise ValueError('Nodal result with no integration point data: %s' % str(key))
        node_key = key + (v.nodeLabel,)
        if node_key in seen:
            raise ValueError('Duplicate element-nodal value: %s' % str(node_key))
        seen.add(node_key)
        represented.add(key)
        d = scalar(v)
        if math.isnan(d) or math.isinf(d):
            raise ValueError('Non-finite extrapolated result: %s' % str(node_key))
        low, high = bounds[key]
        bounded = min(high, max(low, d))
        if bounded != d:
            limited_count += 1
        contributions[(inst, v.nodeLabel)].append(bounded)
    if represented != set(bounds):
        raise ValueError('Some elements have no extrapolated values.')

    nodal = defaultdict(dict)
    for (inst, node), values in contributions.items():
        nodal[inst][node] = sum(values) / float(len(values))

    maxima = defaultdict(dict)
    for (inst, elem), limits in bounds.items():
        maxima[inst][elem] = limits[1]

    minimum = min(x[0] for x in bounds.values())
    maximum = max(x[1] for x in bounds.values())
    return nodal, maxima, (minimum, maximum), limited_count


def write_scalar(frame, odb, name, description, values, position, scalar_type):
    if name in frame.fieldOutputs:
        raise ValueError('Output field already exists: ' + name)
    out = frame.FieldOutput(name=name, description=description, type=scalar_type)
    for inst_name, data_values in values.items():
        labels = sorted(data_values)
        out.addData(position=position,
                    instance=odb.rootAssembly.instances[inst_name],
                    labels=tuple(labels),
                    data=tuple((data_values[label],) for label in labels))


def main():
    from odbAccess import openOdb
    from abaqusConstants import INTEGRATION_POINT, ELEMENT_NODAL, NODAL, CENTROID, SCALAR, ON

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('odb', help='Completed source ODB')
    parser.add_argument('--output', help='New ODB path; default SOURCE_damage_view.odb')
    args = parser.parse_args()
    source = os.path.abspath(args.odb)
    output = os.path.abspath(args.output or
                              os.path.splitext(source)[0] + '_damage_view.odb')
    if not os.path.isfile(source):
        parser.error('Source ODB does not exist: ' + source)
    if source == output or os.path.exists(output):
        parser.error('Output must be a new file: ' + output)
    if os.path.exists(os.path.splitext(source)[0] + '.lck'):
        parser.error('Source ODB is locked. Close the ODB and finish the job first.')
    working = output + '.working.odb'
    if os.path.exists(working):
        parser.error('Temporary ODB already exists: ' + working)

    print('Copying original ODB to a temporary file...')
    shutil.copyfile(source, working)
    odb = None
    processed = 0
    try:
        odb = openOdb(path=working, readOnly=False)
        for step_name in odb.steps.keys():
            step = odb.steps[step_name]
            for index, frame in enumerate(step.frames):
                fields = [field_for(frame, name) for name in ('SDV11', 'SDV12')]
                if all(f is None for f in fields):
                    print('%s frame %d: no damage results, skipped' % (step_name, index))
                    continue
                if any(f is None for f in fields):
                    raise ValueError('Missing SDV11 or SDV12 in %s frame %d' %
                                     (step_name, index))
                results = []
                for prefix, field in zip(('DF', 'DM'), fields):
                    nodal, maxima, bounds, limited_count = prepare_damage(
                        field, INTEGRATION_POINT, ELEMENT_NODAL, ON)
                    if not maxima:
                        continue
                    write_scalar(frame, odb, prefix + '_VIEW',
                                 'Bounded nodal damage for visualization only',
                                 nodal, NODAL, SCALAR)
                    write_scalar(frame, odb, prefix + '_IPMAX',
                                 'Maximum original integration point damage per element',
                                 maxima, CENTROID, SCALAR)
                    results.append('%s IP [%g, %g], limited %d' %
                                   (prefix, bounds[0], bounds[1], limited_count))
                print('%s frame %d/%d, t=%g: %s' %
                      (step_name, index + 1, len(step.frames), frame.frameValue,
                       '; '.join(results)))
                sys.stdout.flush()
                if results:
                    processed += 1
        if not processed:
            raise ValueError('No damage field frames were processed.')
        odb.save()
        odb.close()
        odb = None
        if os.path.exists(output):
            raise ValueError('Output already exists: ' + output)
        os.rename(working, output)
        print('Done. %d frames processed. Open: %s' % (processed, output))
    except Exception:
        if odb is not None:
            odb.close()
        if os.path.exists(working):
            os.remove(working)
        raise


if __name__ == '__main__':
    main()
