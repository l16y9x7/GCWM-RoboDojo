"""Normalize only the copied legacy camera materials for offline rendering.

Never changes task object geometry, rigid-body parameters, collision, or scoring.
The original two USD files and original release manifest are retained outside
Assets. External legacy MDL appearances are approximated by explicit OmniPBR
parameters; missing normal textures are disconnected, retaining authored values.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from assets_validate import bootstrap_usd


TARGETS = ('Object/CustomBenchmark/Geometry/camera_stand/00000/object.usd',
           'Sensor/Camera/realsense.usd')
MATERIALS = {
    'Aluminum_Anodized.mdl': ((0.35, 0.35, 0.35), 1.0, 0.35),
    'Aluminum_Cast.mdl': ((0.55, 0.55, 0.55), 1.0, 0.5),
    'Plastic_ABS.mdl': ((0.12, 0.12, 0.12), 0.0, 0.4),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_signature(stage):
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() in ('Material','Shader','NodeGraph'):
            continue
        rows.append([str(prim.GetPath()), str(prim.GetTypeName()), str(prim.GetAppliedSchemas()),
            [(a.GetName(), str(a.Get()), [str(c) for c in a.GetConnections()]) for a in prim.GetAttributes()],
            [(r.GetName(), [str(t) for t in r.GetTargets()]) for r in prim.GetRelationships()]])
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True)
    args = p.parse_args()
    bootstrap_usd()
    from pxr import Gf, Sdf, Usd
    release=args.release.resolve(); root=release/'Assets'
    manifest_path=release/'asset_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    assert manifest['benchmark_id']=='custom10' and manifest['release_id']=='custom10-v0.1.0'
    if (release/'material_normalization/report.json').exists():
        print((release/'material_normalization/report.json').read_text());return
    backup=release/'material_normalization/original';backup.mkdir(parents=True,exist_ok=False)
    shutil.copy2(manifest_path,backup/'asset_manifest.json')
    records=[]
    for relative in TARGETS:
        path=root/relative
        assert path.resolve().is_relative_to(root) and not path.is_symlink()
        entry=next(f for f in manifest['files'] if f['path'].endswith('/Assets/'+relative))
        assert sha(path)==entry['sha256'], 'Unexpected asset modification'
        original=backup/relative;original.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,original)
        stage=Usd.Stage.Open(str(path));signature=geometry_signature(stage);changes=[];missing=[]
        for prim in stage.Traverse():
            if prim.GetTypeName()!='Shader':continue
            attr=prim.GetAttribute('info:mdl:sourceAsset');value=attr.Get() if attr else None
            if value and value.path.startswith(('http:','https:')):
                name=value.path.rsplit('/',1)[-1]
                assert name in MATERIALS, 'Unreviewed remote material'
                color,metal,rough=MATERIALS[name]
                attr.Set(Sdf.AssetPath('OmniPBR.mdl'))
                prim.GetAttribute('info:mdl:sourceAsset:subIdentifier').Set('OmniPBR')
                for key,typ,val in [('diffuse_color_constant',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),
                                    ('metallic_constant',Sdf.ValueTypeNames.Float,metal),
                                    ('reflection_roughness_constant',Sdf.ValueTypeNames.Float,rough)]:
                    a=prim.GetAttribute('inputs:'+key)
                    if not a or not a.HasAuthoredValueOpinion():prim.CreateAttribute('inputs:'+key,typ).Set(val)
                changes.append({'prim':str(prim.GetPath()),'from':value.path,'to':'OmniPBR.mdl','parameters':{'color':color,'metallic':metal,'roughness':rough}})
            fileattr=prim.GetAttribute('inputs:file');value=fileattr.Get() if fileattr else None
            if value and value.path=='/home/kaslensu/Desktop/textures/Image_0.png':
                fileattr.Clear();missing.append(str(prim.GetPath()))
                changes.append({'prim':str(prim.GetPath()),'removed_missing_texture':value.path})
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                connections=attr.GetConnections()
                if any(str(c.GetPrimPath()) in missing for c in connections):
                    assert prim.GetTypeName() in ('Shader','Material','NodeGraph')
                    attr.SetConnections([c for c in connections if str(c.GetPrimPath()) not in missing])
                    changes.append({'disconnected_input':str(attr.GetPath()),'retained_authored_value':str(attr.Get())})
        assert geometry_signature(stage)==signature, 'Non-material state changed'
        temp=path.with_name(path.stem+'.normalized.usd');stage.GetRootLayer().Export(str(temp))
        check=Usd.Stage.Open(str(temp));assert geometry_signature(check)==signature
        os.replace(temp,path)
        records.append({'path':relative,'before_sha256':entry['sha256'],'after_sha256':sha(path),
            'geometry_physics_signature':signature,'geometry_physics_unchanged':True,'changes':changes})
        entry.update({'pre_material_normalization_sha256':entry['sha256'],'sha256':sha(path),'bytes':path.stat().st_size,
                      'material_normalization':'material_normalization/report.json'})
    manifest['total_bytes']=sum(f['bytes'] for f in manifest['files'])
    manifest['material_normalization']='material_normalization/report.json'
    report={'benchmark_id':'custom10','policy_executed':False,'geometry_collision_scoring_changed':False,
            'appearance_note':'Only copied camera/stand materials normalized; remote MDLs approximated with built-in OmniPBR and unavailable normal texture removed.',
            'files':records}
    (release/'material_normalization/report.json').write_text(json.dumps(report,indent=2)+'\n')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
