"""
This file is for defining the autonomous object / target place location configuration.
"""

base_colors_rgb = {
    "SimplerPutEggplantInBasketScene": {
        "eggplant": [63, 14, 112],
        "basket": [188, 165, 112],
        "gripper": [34, 34, 34],
    }
}

color_tolerance = {
    "SimplerPutEggplantInBasketScene": {
        "eggplant": [10, 10, 10],
        "basket": [10, 20, 20],
        "gripper": [90, 10, 1],
    }
}


def get_task_object_location(
    image_np,
    return_mask=False,
    task_name="SimplerPutEggplantInBasketScene",
    object_name="eggplant",
):
    # use cv2 to detect the center of area where color is close to purple (60,
    # 11, 107) in RGB
    import cv2
    import numpy as np

    base_rgb = base_colors_rgb[task_name][object_name]
    t_color = color_tolerance[task_name][object_name]
    base_hsv = cv2.cvtColor(np.uint8([[base_rgb]]), cv2.COLOR_RGB2HSV)[0][0]
    lower_hsv = np.array(
        [
            max(0, base_hsv[0] - t_color[0]),
            max(0, base_hsv[1] - t_color[1]),
            max(0, base_hsv[2] - t_color[2]),
        ]
    )
    upper_hsv = np.array(
        [
            min(179, base_hsv[0] + t_color[0]),
            min(255, base_hsv[1] + t_color[1]),
            min(255, base_hsv[2] + t_color[2]),
        ]
    )
    image_hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(image_hsv, lower_hsv, upper_hsv)
    if return_mask:
        return mask > 0
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x_mean = int(np.mean(xs))
    y_mean = int(np.mean(ys))
    return (x_mean, y_mean)


if __name__ == "__main__":
    import cv2

    image_np = cv2.imread("im_0.png")
    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    eggplant_mask = get_task_object_location(
        image_np, return_mask=True, object_name="eggplant"
    )
    basket_mask = get_task_object_location(
        image_np, return_mask=True, object_name="basket"
    )
    gripper_mask = get_task_object_location(
        image_np, return_mask=True, object_name="gripper"
    )
    cv2.imwrite("eggplant_mask.png", eggplant_mask * 255)
    cv2.imwrite("basket_mask.png", basket_mask * 255)
    cv2.imwrite("gripper_mask.png", gripper_mask * 255)
    print(
        "Eggplant location:", get_task_object_location(image_np, object_name="eggplant")
    )
    print("Basket location:", get_task_object_location(image_np, object_name="basket"))
    print(
        "Gripper location:", get_task_object_location(image_np, object_name="gripper")
    )
