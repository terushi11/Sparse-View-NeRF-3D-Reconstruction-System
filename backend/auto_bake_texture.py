import bpy
import sys
import os
import math
from mathutils import Vector

LABEL_VALUES = [60, 120, 180, 240]
MIN_PART_VERTICES = 200


def blender_args():
    """Return args after -- when running Blender from CLI."""
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1:]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_glb(path: str):
    bpy.ops.import_scene.gltf(filepath=path)


def get_mesh_objects():
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def join_meshes(mesh_objs):
    """Join multiple mesh objects into one."""
    if not mesh_objs:
        return None
    if len(mesh_objs) == 1:
        return mesh_objs[0]

    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def ensure_uv(obj):
    """Create UVs if missing using Smart UV Project."""
    if obj.data.uv_layers and len(obj.data.uv_layers) > 0:
        return

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")


def remove_old_bake_image(name):
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])


def create_bake_image(out_path: str, size=2048, name="BakeImage"):
    remove_old_bake_image(name)
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False)
    img.filepath_raw = out_path
    img.file_format = "PNG"
    return img


def ensure_material(obj):
    """Make sure object has at least one material using nodes."""
    if not obj.material_slots:
        mat = bpy.data.materials.new(name="AutoMaterial")
        obj.data.materials.append(mat)

    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            mat = bpy.data.materials.new(name="AutoMaterial")
            slot.material = mat
        mat.use_nodes = True


def attach_image_node_as_active(obj, img, node_name="BakeImage"):
    ensure_material(obj)

    for slot in obj.material_slots:
        mat = slot.material
        nt = mat.node_tree

        tex = nt.nodes.get(node_name)
        if tex is None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.name = node_name
            tex.label = node_name

        tex.image = img
        nt.nodes.active = tex

def attach_image_node_as_active_to_many(objects, img, node_name="BakeImage"):
    for obj in objects:
        attach_image_node_as_active(obj, img, node_name=node_name)

def set_cycles_bake_settings_for_diffuse():
    bpy.context.scene.render.engine = "CYCLES"

    # Use normal-looking settings for the visible baked texture
    bpy.context.scene.view_settings.view_transform = 'Standard'
    bpy.context.scene.view_settings.look = "None"
    bpy.context.scene.view_settings.exposure = 0
    bpy.context.scene.view_settings.gamma = 1

    try:
        bpy.context.scene.cycles.device = "CPU"
    except Exception:
        pass

    bpy.context.scene.cycles.bake_type = "DIFFUSE"
    bpy.context.scene.render.bake.use_pass_direct = False
    bpy.context.scene.render.bake.use_pass_indirect = False
    bpy.context.scene.render.bake.use_pass_color = True
    bpy.context.scene.render.bake.margin = 8


def set_cycles_bake_settings_for_emit():
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.view_settings.view_transform = "Standard"
    bpy.context.scene.view_settings.look = "None"
    bpy.context.scene.view_settings.exposure = 0
    bpy.context.scene.view_settings.gamma = 1

    try:
        bpy.context.scene.cycles.device = "CPU"
    except Exception:
        pass

    bpy.context.scene.cycles.bake_type = "EMIT"
    bpy.context.scene.render.bake.use_pass_direct = False
    bpy.context.scene.render.bake.use_pass_indirect = False
    bpy.context.scene.render.bake.use_pass_color = True
    bpy.context.scene.render.bake.margin = 0


def bake_to_image(obj, img, out_path, bake_type="DIFFUSE"):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    if bake_type == "EMIT":
        set_cycles_bake_settings_for_emit()
    else:
        set_cycles_bake_settings_for_diffuse()

    bpy.ops.object.bake(type=bake_type)

    img.filepath_raw = out_path
    img.file_format = "PNG"

    try:
        img.save()
    except Exception as e:
        print(f"WARNING: img.save() failed for {out_path}: {e}")

    # Keep save_render for DIFFUSE only
    if bake_type != "EMIT":
        try:
            img.save_render(out_path)
        except Exception as e:
            print(f"WARNING: img.save_render() failed for {out_path}: {e}")

    if not os.path.exists(out_path):
        print(f"WARNING: file still missing after save attempts: {out_path}")

    print(f"{bake_type} bake saved to: {out_path}")
    print(f"Exists after save? {os.path.exists(out_path)}")

def bake_many_objects_to_image(objects, img, out_path, bake_type="EMIT"):
    if not objects:
        raise RuntimeError("No objects provided for multi-object bake.")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)

    bpy.context.view_layer.objects.active = objects[0]

    for obj in objects:
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
            break

    if bake_type == "EMIT":
        set_cycles_bake_settings_for_emit()
    else:
        set_cycles_bake_settings_for_diffuse()

    bpy.ops.object.bake(type=bake_type)

    img.filepath_raw = out_path
    img.file_format = "PNG"

    try:
        img.save()
    except Exception as e:
        print(f"WARNING: img.save() failed for {out_path}: {e}")

    if bake_type != "EMIT":
        try:
            img.save_render(out_path)
        except Exception as e:
            print(f"WARNING: img.save_render() failed for {out_path}: {e}")

    if not os.path.exists(out_path):
        print(f"WARNING: file still missing after save attempts: {out_path}")

    print(f"{bake_type} multi-object bake saved to: {out_path}")
    print(f"Exists after save? {os.path.exists(out_path)}")

def separate_loose_parts(obj):
    print(f"[INFO] Separating loose parts for: {obj.name}")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    print("[INFO] Finished separating loose parts")

def mesh_size_score(obj):
    return len(obj.data.vertices)

def object_world_center(obj):
    """
    World-space center using the object's bounding box center.
    """
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    cx = sum(v.x for v in corners) / 8.0
    cy = sum(v.y for v in corners) / 8.0
    cz = sum(v.z for v in corners) / 8.0
    return (cx, cy, cz)

def squared_distance(a, b):
    return (
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2 +
        (a[2] - b[2]) ** 2
    )


def weighted_mean(points_with_weights):
    total_w = sum(w for _, w in points_with_weights)
    if total_w <= 0:
        return points_with_weights[0][0]

    x = sum(p[0] * w for p, w in points_with_weights) / total_w
    y = sum(p[1] * w for p, w in points_with_weights) / total_w
    z = sum(p[2] * w for p, w in points_with_weights) / total_w
    return (x, y, z)


def cluster_mesh_parts_into_oranges(mesh_objs, num_oranges, max_iters=30):
    """
    Cluster ALL loose mesh parts into num_oranges spatial groups,
    then order those groups by turntable slot position:
    1 = top, 2 = right, 3 = bottom, 4 = left.
    """
    if len(mesh_objs) < num_oranges:
        raise RuntimeError(
            f"Not enough mesh parts to cluster into {num_oranges} oranges. Found {len(mesh_objs)} parts."
        )

    points = []
    for obj in mesh_objs:
        center = object_world_center(obj)
        weight = max(1, mesh_size_score(obj))
        points.append({
            "obj": obj,
            "center": center,
            "weight": weight,
        })

    # Initialize centroids from the largest parts
    seeds = sorted(points, key=lambda d: d["weight"], reverse=True)[:num_oranges]
    centroids = [s["center"] for s in seeds]

    for iter_idx in range(max_iters):
        print(f"[CLUSTER] Iteration {iter_idx + 1}/{max_iters}")
        groups = [[] for _ in range(num_oranges)]

        for item in points:
            dists = [squared_distance(item["center"], c) for c in centroids]
            idx = min(range(num_oranges), key=lambda i: dists[i])
            groups[idx].append(item)

        new_centroids = []
        for i, group in enumerate(groups):
            if not group:
                new_centroids.append(centroids[i])
                continue

            pts = [(g["center"], g["weight"]) for g in group]
            new_centroids.append(weighted_mean(pts))

        moved = sum(math.sqrt(squared_distance(centroids[i], new_centroids[i])) for i in range(num_oranges))
        centroids = new_centroids

        if moved < 1e-5:
            break

    # Assign groups by turntable slot positions:
    # 1 = top, 2 = right, 3 = bottom, 4 = left
    grouped = []
    for i, group in enumerate(groups):
        if not group:
            continue

        cx = sum(g["center"][0] for g in group) / len(group)
        cy = sum(g["center"][1] for g in group) / len(group)

        grouped.append({
            "group": group,
            "cx": cx,
            "cy": cy,
        })

    if len(grouped) != num_oranges:
        raise RuntimeError(
            f"Expected {num_oranges} grouped oranges, but got {len(grouped)}."
        )

    orange_groups = []

    if num_oranges == 1:
        orange_groups = [[g["obj"] for g in grouped[0]["group"]]]

    elif num_oranges == 2:
        grouped_sorted = sorted(grouped, key=lambda item: item["cy"], reverse=True)
        orange_groups = [[g["obj"] for g in item["group"]] for item in grouped_sorted]

    elif num_oranges == 3:
        top_item = max(grouped, key=lambda item: item["cy"])
        remaining = [g for g in grouped if g is not top_item]

        bottom_item = min(remaining, key=lambda item: item["cy"])
        remaining = [g for g in remaining if g is not bottom_item]

        right_item = remaining[0]

        ordered = [top_item, right_item, bottom_item]
        orange_groups = [[g["obj"] for g in item["group"]] for item in ordered]

    elif num_oranges == 4:
        top_item = max(grouped, key=lambda item: item["cy"])
        remaining = [g for g in grouped if g is not top_item]

        bottom_item = min(remaining, key=lambda item: item["cy"])
        remaining = [g for g in remaining if g is not bottom_item]

        right_item = max(remaining, key=lambda item: item["cx"])
        left_item = min(remaining, key=lambda item: item["cx"])

        ordered = [top_item, right_item, bottom_item, left_item]
        orange_groups = [[g["obj"] for g in item["group"]] for item in ordered]

    else:
        raise RuntimeError(f"Unsupported num_oranges: {num_oranges}")

    if len(orange_groups) != num_oranges:
        raise RuntimeError(
            f"Expected {num_oranges} orange groups after clustering, but got {len(orange_groups)}."
        )

    print("[ORDER] Orange groups assigned by turntable positions:")
    if num_oranges == 3:
        print("   Slot 1 = top")
        print("   Slot 2 = right")
        print("   Slot 3 = bottom")
    elif num_oranges == 4:
        print("   Slot 1 = top")
        print("   Slot 2 = right")
        print("   Slot 3 = bottom")
        print("   Slot 4 = left")

    return orange_groups


def get_orange_object_groups(num_oranges: int):
    mesh_objs = get_mesh_objects()
    if not mesh_objs:
        raise RuntimeError("No mesh objects found after import.")

    if len(mesh_objs) == 1:
        separate_loose_parts(mesh_objs[0])
        mesh_objs = get_mesh_objects()

    mesh_objs = [obj for obj in mesh_objs if obj.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No mesh parts found after separating loose parts.")

    print(f"[INFO] Mesh parts before filtering: {len(mesh_objs)}")

    mesh_objs = [obj for obj in mesh_objs if mesh_size_score(obj) >= MIN_PART_VERTICES]
    if len(mesh_objs) < num_oranges:
        raise RuntimeError(
            f"Too few mesh parts remain after filtering. "
            f"Need at least {num_oranges}, got {len(mesh_objs)}."
        )

    print(f"[INFO] Mesh parts after filtering small fragments: {len(mesh_objs)}")

    orange_groups = cluster_mesh_parts_into_oranges(mesh_objs, num_oranges)

    print(f"👉 Detected {len(orange_groups)} orange groups")
    for idx, group in enumerate(orange_groups, start=1):
        print(f"   Orange {idx}: {len(group)} part(s)")

    return orange_groups

def copy_uv_from_source_to_target(source_obj, target_obj):
    source_uv = source_obj.data.uv_layers.active
    if source_uv is None:
        raise RuntimeError(f"Source object '{source_obj.name}' has no active UV layer.")

    if not target_obj.data.uv_layers:
        target_obj.data.uv_layers.new(name="UVMap")

    target_uv = target_obj.data.uv_layers.active

    if len(source_obj.data.loops) != len(target_obj.data.loops):
        raise RuntimeError(
            f"UV copy failed: loop count mismatch between '{source_obj.name}' and '{target_obj.name}'."
        )

    for i, loop in enumerate(source_obj.data.loops):
        target_uv.data[i].uv = source_uv.data[i].uv.copy()


def duplicate_object_with_shared_geometry(obj, new_name):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.duplicate(linked=False)
    dup = bpy.context.view_layer.objects.active
    dup.name = new_name
    return dup


def remove_all_materials(obj):
    obj.data.materials.clear()


def create_emission_material(name, gray_value):
    if name in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[name])

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")

    g = float(gray_value) / 255.0
    emit.inputs["Color"].default_value = (g, g, g, 1.0)
    emit.inputs["Strength"].default_value = 1.0

    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat

def snap_id_map_to_labels(id_map_path: str):
    import cv2
    import numpy as np

    img = cv2.imread(id_map_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Could not read ID map for snapping: {id_map_path}")

    print("ID map min/max before snap:", int(img.min()), int(img.max()))

    labels = np.array(LABEL_VALUES, dtype=np.int16)
    img16 = img.astype(np.int16)

    snapped = np.zeros_like(img, dtype=np.uint8)

    non_black = img > 5
    if np.any(non_black):
        diffs = np.abs(img16[..., None] - labels[None, None, :])
        nearest_idx = np.argmin(diffs, axis=2)
        snapped_vals = labels[nearest_idx].astype(np.uint8)
        snapped[non_black] = snapped_vals[non_black]

    unique_vals = np.unique(snapped)
    print("ID map unique values after snap:", unique_vals.tolist())

    cv2.imwrite(id_map_path, snapped)
    print("✅ Snapped orange ID map to label values:", LABEL_VALUES)

def build_identity_bake_objects(num_oranges):
    """
    Duplicate ALL mesh parts, grouped per orange, and assign the same gray label
    to every part belonging to the same orange.
    """
    orange_groups = get_orange_object_groups(num_oranges)

    identity_parts = []

    for orange_idx, group in enumerate(orange_groups):
        label_value = LABEL_VALUES[orange_idx]
        mat = create_emission_material(f"OrangeIDMat_{orange_idx + 1}", label_value)

        for part_idx, source_obj in enumerate(group, start=1):
            dup = duplicate_object_with_shared_geometry(
                source_obj,
                f"OrangeIdentity_{orange_idx + 1}_{part_idx}"
            )
            remove_all_materials(dup)
            dup.data.materials.append(mat)
            ensure_uv(dup)
            identity_parts.append(dup)

    print(f"✅ Built {len(identity_parts)} identity mesh part(s) across {len(orange_groups)} oranges")
    return identity_parts


def main():
    args = blender_args()
    if len(args) < 4:
        raise SystemExit(
            "Usage: blender -b -P auto_bake_texture.py -- "
            "<model.glb> <out_texture.png> <out_orange_id_map.png> <num_oranges>"
        )

    glb_path = os.path.abspath(args[0])
    out_texture_png = os.path.abspath(args[1])
    out_id_map_png = os.path.abspath(args[2])
    num_oranges = int(args[3])

    print("GLB:", glb_path)
    print("Texture OUT:", out_texture_png)
    print("Orange ID Map OUT:", out_id_map_png)
    print("Num oranges:", num_oranges)

    if not os.path.exists(glb_path):
        raise RuntimeError(f"GLB file not found: {glb_path}")

    if num_oranges < 1 or num_oranges > 4:
        raise RuntimeError("num_oranges must be between 1 and 4.")

    os.makedirs(os.path.dirname(out_texture_png), exist_ok=True)
    os.makedirs(os.path.dirname(out_id_map_png), exist_ok=True)

    clear_scene()
    import_glb(glb_path)

    mesh_objs = get_mesh_objects()
    if not mesh_objs:
        raise RuntimeError("No mesh objects found after import.")

    # Normal texture bake object
    texture_obj = join_meshes(mesh_objs)
    ensure_uv(texture_obj)

    texture_img = create_bake_image(out_texture_png, size=2048, name="BakedTexture")
    attach_image_node_as_active(texture_obj, texture_img, node_name="BakeImage_Texture")
    bake_to_image(texture_obj, texture_img, out_texture_png, bake_type="DIFFUSE")

    # Orange identity map bake object
    print("👉 Building identity objects...")
    identity_objects = build_identity_bake_objects(num_oranges)
    print(f"[INFO] Total identity objects to bake: {len(identity_objects)}")
    print("✅ Identity objects ready")

    id_img = create_bake_image(out_id_map_png, size=2048, name="OrangeIDMap")
    try:
        id_img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass

    attach_image_node_as_active_to_many(identity_objects, id_img, node_name="BakeImage_IDMap")
    bake_many_objects_to_image(identity_objects, id_img, out_id_map_png, bake_type="EMIT")
    snap_id_map_to_labels(out_id_map_png)

    print("Checking final outputs...")
    print("Texture exists:", os.path.exists(out_texture_png), out_texture_png)
    print("ID map exists :", os.path.exists(out_id_map_png), out_id_map_png)

    if not os.path.exists(out_texture_png):
        raise RuntimeError(f"Texture output was not created: {out_texture_png}")

    if not os.path.exists(out_id_map_png):
        raise RuntimeError(f"Orange ID map output was not created: {out_id_map_png}")

    print("✅ Done. Generated baked texture and orange identity map.")


if __name__ == "__main__":
    main()
