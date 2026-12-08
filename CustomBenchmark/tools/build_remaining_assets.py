"""Build the nine independent task asset sets on host 63, never in a live release."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import sys
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from custom_benchmark.tasks.catalog import TASK_IDS,build_task
from custom_benchmark.tasks.common import part_vertices,object_vertices
from assets_validate import bootstrap_usd


def write_asset(directory,obj):
    import numpy as np
    from scipy.spatial import ConvexHull
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade,Vt
    directory.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(directory/'object.usda'))
    UsdGeom.SetStageMetersPerUnit(stage,1.0);UsdGeom.SetStageUpAxis(stage,'Z')
    root=UsdGeom.Xform.Define(stage,'/Object').GetPrim();stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(max(.05,min(.5,obj.get('mass',.05))))
    root.AddAppliedSchema('PhysxRigidBodyAPI')
    root.CreateAttribute('physxRigidBody:enableCCD',Sdf.ValueTypeNames.Bool).Set(True)
    vertices=[];faces=[];ranges=[];offset=0;faceoff=0
    for index,part in enumerate(obj['parts']):
        points=part_vertices(part);hull=ConvexHull(points)
        triangles=hull.simplices.copy()
        for i,tri in enumerate(triangles):
            if np.dot(np.cross(points[tri[1]]-points[tri[0]],points[tri[2]]-points[tri[0]]),hull.equations[i,:3])<0:
                triangles[i]=tri[::-1]
        vertices.append(points);faces.append(triangles+offset)
        ranges.append((index,faceoff,len(triangles),part.get('color',[.5,.5,.5])))
        offset+=len(points);faceoff+=len(triangles)
        if part.get('collision',True):
            mesh=UsdGeom.Mesh.Define(stage,f'/Object/Collisions/Part{index:03d}')
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr([3]*len(triangles));mesh.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateVisibilityAttr('invisible');mesh.CreatePurposeAttr('guide')
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
            mesh.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
            mesh.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0005)
            mesh.GetPrim().CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.0)
    # Combined first visual mesh supports the existing engine's bbox accessor.
    visual=UsdGeom.Mesh.Define(stage,'/Object/Visual')
    points=np.concatenate(vertices);triangles=np.concatenate(faces)
    visual.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    visual.CreateFaceVertexCountsAttr([3]*len(triangles));visual.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
    visual.CreateSubdivisionSchemeAttr('none');visual.CreateDoubleSidedAttr(True)
    # Define the visual before collision prims in traversal order for bbox use.
    root.SetChildrenReorder(['Visual','Collisions','Looks'])
    for index,start,count,color in ranges:
        material=UsdShade.Material.Define(stage,f'/Object/Looks/Mat{index}')
        shader=UsdShade.Shader.Define(stage,f'/Object/Looks/Mat{index}/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,color)))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.65)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        subset=UsdGeom.Subset.CreateGeomSubset(visual,f'mat{index}','face',list(range(start,start+count)),'materialBind','partition')
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    stage.GetRootLayer().Save();stage.GetRootLayer().Export(str(directory/'object.usd'),args={'format':'usdc'})
    lo,hi=points.min(axis=0),points.max(axis=0);extents=hi-lo
    corners=np.asarray(list(itertools.product(*zip(lo,hi))))
    radius=float(np.linalg.norm(corners[:,:2],axis=1).max())
    footprint={'center':[0.,0.,float(lo[2]),1.,0.,0.,0.],'radius':radius}
    metadata={'uuid':str(uuid.uuid5(uuid.NAMESPACE_URL,json.dumps(obj,sort_keys=True))),
      'physics':{'mass':max(.05,min(.5,obj.get('mass',.05))),'static_friction':.8,'dynamic_friction':.6,'collision':any(p.get('collision',True) for p in obj['parts'])},
      'geometry':{'aligned_bbox':{'vertices':corners.tolist(),'extents':extents.tolist()},'oriented_bbox':{'vertices':corners.tolist(),'extents':extents.tolist()},'bbox':extents.tolist(),'center':((lo+hi)/2).tolist(),'radius':radius},
      'active':{'place':{'up':{'orientation':[1,0,0,0],'projection_circle':footprint,'contact_circle':footprint}},'functional':{}},'passive':{'functional':{},'support':{}}}
    (directory/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (directory/'description.json').write_text(json.dumps({'description':[obj.get('description','a task component')]}))
    (directory/'provenance.json').write_text(json.dumps({'source':'procedural CustomBenchmark task specification','license':'MIT','unit':'metre','shape':'independent convex primitive compound; cavities remain empty','spec_sha256':hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()},indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base-assets',type=Path,required=True)
    parser.add_argument('--output-assets',type=Path,required=True)
    parser.add_argument('--tasks',nargs='+',default=list(TASK_IDS))
    args=parser.parse_args();bootstrap_usd()
    root=args.output_assets.resolve();base=args.base_assets.resolve()
    if root==base:raise ValueError('Never modify the active asset release')
    reference=json.loads((base/'Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json').read_text())
    origin=[*reference['Table']['default_pos'][:2],reference['Table']['default_pos'][2]+reference['Table']['scale'][2]/2]
    report=[]
    for task_id in args.tasks:
        for seed in range(3):
            for layout_id in range(3):
                spec=build_task(task_id,seed,layout_id);variant=seed*3+layout_id
                layout={key:deepcopy(reference[key]) for key in ('Room','Table','Ground','Background','Light') if key in reference}
                if 'camera_stand' in reference.get('Geometry',{}):layout['Geometry']={'camera_stand':deepcopy(reference['Geometry']['camera_stand'])}
                layout['Rigid']={}
                for label,obj in spec.objects.items():
                    category='cb_'+task_id+'_'+label
                    path=root/'Object/CustomBenchmark/Rigid'/category/f'{variant:05d}'
                    write_asset(path,obj)
                    pos=[a+b for a,b in zip(origin,obj['position'])]
                    layout['Rigid'][category]=[{'category':category,'category_idx':variant,'label':label,'group':None,
                        'xlim':[pos[0],pos[0]],'ylim':[pos[1],pos[1]],'zlim':None,'qpos':[1,0,0,0],'rotate_deg':0,'rotate_rand':False,
                        'relative_plane':'Table','place_tag':None,'margin':0.0,'check_mode':'bbox','need_check_stable':False,
                        'default_pos':pos,'default_ori':obj.get('quaternion',[1,0,0,0]),'scale':[1,1,1],
                        'physics':{'mass':max(.05,min(.5,obj.get('mass',.05))),'collision':any(p.get('collision',True) for p in obj['parts']),
                                   'kinematic':not obj.get('dynamic',True),'contact_report':True,'static_friction':.8,'dynamic_friction':.6,'restitution':0.0},'visual':{}}]
                dest=root/'Eval_Layout/CustomBenchmark/arx_x5'/str(seed)/f'{task_id}_{layout_id}.json'
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(layout,indent=2))
                private=root/'TaskSpecs'/task_id/f'{seed}_{layout_id}.json';private.parent.mkdir(parents=True,exist_ok=True)
                private.write_text(json.dumps(asdict(spec),indent=2))
                report.append({'task_id':task_id,'seed':seed,'layout_id':layout_id,'objects':len(spec.objects),'layout_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
                print(json.dumps(report[-1]),flush=True)
    (root.parent/'generated_tasks.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
