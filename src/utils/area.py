import bpy


def find_image_editor_areas():
    areas = []
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "IMAGE_EDITOR":
                areas.append(area)
    return areas


def check_region_is_ai(region):
    # Keep saved legacy workspaces usable after the add-on/category rename.
    return region.type == "UI" and region.active_panel_category in {
        "InfHeartOS", "AIStudio", "BlenderAIStudio",
    }


def find_ai_image_editor_space_data():
    # bpy.context.region.active_panel_category
    panel_data = []
    for area in find_image_editor_areas():
        for region in area.regions:
            if check_region_is_ai(region):
                panel_data.append(area.spaces.active)
    return panel_data


if __name__ == "__main__":
    print(find_ai_image_editor_space_data())
