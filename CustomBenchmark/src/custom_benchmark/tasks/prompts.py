"""Public instructions and rubrics for the custom tasks. Layout-specific values come from the scene builder."""

TASK_PROMPTS = {
    "match_containers_and_lids": (
        "Match the three separate lids to the three open containers by the size and shape of "
        "their openings; colors do not identify a pair. Put each lid's locating skirt inside the "
        "matching opening and seat its cap flat on the rim. Leave the two grey distractor lids "
        "where they are. Keep every container upright on the table and open both grippers.",
        "25 points per correctly seated lid; 25 further points for the complete stable "
        "arrangement with the distractor lids undisturbed.",
    ),
    "retrieve_from_storage_rack": (
        "Retrieve the {color} {shape} from the {location} compartment of the white storage rack "
        "and place it inside the blue receiving tray in front of the rack. Pull it out through "
        "the open front of its compartment, leave all other items in their original compartments "
        "and positions. Left and right are from the robot's viewpoint.",
        "50 points for the target delivered, 25 for preserving all neighbors, 25 for the complete "
        "released and stable result.",
    ),
    "remembered_order_sorting": (
        "For the first 3 seconds, observe and memorize the order on the white card at the far "
        "edge of the table. Each row shows "
        "an object icon with shape and color on the left, and its destination basket color on the "
        "right. Then place the matching items into their trays. Leave any unmatched object on "
        "the table. Each action step takes 0.04 seconds of simulation time.",
        "100 for correct sorting, 0 otherwise.",
    ),
    "insert_slider_into_rail": (
        "Insert the orange flanged slider through the OPEN FRONT END of the blue guide rail, then "
        "slide it along the channel to the rear stop. The rail's narrow top slot retains the wide "
        "lower flange: do not try to drop the slider in from above. Keep its long axis aligned "
        "with the rail and its handle upright. Seat the flange on the channel floor, release it "
        "at the rear stop, open both grippers, and hold still.",
        "30 for passing through the front end, 100 for reaching the end and opening both "
        "grippers.",
    ),
    "connect_plates_with_pin": (
        "Connect the blue lower plate and orange upper plate with the green-headed square pin. "
        "Keep the blue plate's feet on the table, place the orange plate flat on the blue plate, "
        "and align their square through-holes. Insert the pin vertically through BOTH holes until "
        "the green head rests on the orange plate. The pin tip must protrude below the blue "
        "plate's hole but stay clear of the table. Finish with open grippers.",
        "100 for completing the task and opening both grippers, 0 otherwise.",
    ),
    "assemble_two_level_shelf": (
        "Assemble the two-level shelf from the blue base, four orange posts, and the grey upper "
        "panel. Insert each post's narrow lower peg into one base socket until seated. Lower the "
        "grey panel over all four top pegs so it rests on the post shoulders. Open both grippers "
        "at the end.",
        "10 for each inserted post, and 100 for completing the task and opening both grippers.",
    ),
    "partition_pack_close_box": (
        "Prepare a packed compartment box. Open the box and insert both gray divider panels "
        "vertically into the paired wall guides to form three compartments. Put the red block "
        "into the left compartment, blue cylinder into the middle, and yellow block into the "
        "right, matching the colored front-rim marks. Finish the packing by seating the lid fully "
        "with its skirt around the box. Release everything and fully open both grippers, provide "
        "at least 0.3 seconds of quiet observations.",
        "10 for each inserted divider, and 10 for each packed item; 100 for completing the task "
        "and opening both grippers.",
    ),
    "arrange_tableware_relations": (
        "Arrange the tableware from the robot's viewpoint: place the fork to the left of the "
        "plate, the spoon to its right, and the upright cup behind the plate, farther from the "
        "robot. Center the fork and spoon beside the plate with 1.5-5.5 cm edge gaps; center the "
        "cup behind it with a 2-6 cm edge gap. Lay the fork and spoon flat and parallel, both "
        "face up: the fork rests on its back and the spoon's bowl opens upward. Point both "
        "handles toward the robot. Leave every item resting separately on the tabletop, "
        "fully open both grippers, and pause to check stability.",
        "- 25 points each for correctly placing the fork, spoon and cup relative to an upright "
        "plate.\n- The final 25 points require all four items to satisfy the complete arrangement "
        "simultaneously, without overlap, with both grippers open and the arrangement stable.\n- "
        "Task success requires that final complete arrangement; historical partial credits alone "
        "do not constitute success.",
    ),
    "sort_by_comparative_conditions": (
        "Use the white open reference cup to compare object heights. Put objects {outside_height} "
        "than that cup AND initially outside the grey tray into the red tray (Zone A). Put "
        "objects {inside_height} than the cup AND initially inside the grey tray into the blue "
        "tray (Zone B). Stand each sorted cylinder upright on a circular end. "
        "Leave every other object, including the reference cup, at its original "
        "position. Finish by opening both grippers, and wait for stability.",
        "60 points divided over selected items in the correct trays; 100 for completing all "
        "conditions together.",
    ),
    "restore_compartment_positions": (
        "For the first 3 seconds, observe and memorize the tray arrangement. Then restore it. "
        "Leave any unmatched object on the table. Each action step takes 0.04 seconds of simulation time.",
        "20 points for each correctly arranged item; 100 for completing all conditions together.",
    ),
}


def public_prompt(task_id, **fields):
    task, scoring = TASK_PROMPTS[task_id]
    return task.format(**fields) + "\n\n## Scoring\n\n" + scoring
