import json
from functools import partial

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


class MarkerNode(Node):
    def __init__(self):
        super().__init__("go1_markers")
        cv2.setNumThreads(1)
        self.dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        self.publisher = self.create_publisher(String, "/aruco/detections", 10)
        # большой кадр передаётся фрагментами; пропущенный фрагмент можно запросить повторно
        camera_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.started = set()
        for camera in ("camera", "camera_chin", "camera_left", "camera_right", "camera_rearDown"):
            self.create_subscription(Image, f"/{camera}/image_raw", partial(self.detect, camera), camera_qos)

    def detect(self, camera, image):
        if (image.encoding != "rgb8" or not image.width or not image.height
                or image.step < image.width * 3 or len(image.data) != image.height * image.step):
            return
        if camera not in self.started:
            self.get_logger().info(f"{camera}: {image.width}x{image.height} {image.encoding}")
            self.started.add(camera)
        # учитываем выравнивание строк камеры, чтобы не сместить углы метки
        rows = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)
        rgb = rows[:, :image.width * 3].reshape(image.height, image.width, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        _, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary)
        # судья считает уникальные id сам, здесь только наблюдения этого кадра
        visible = sorted(set(ids.flatten().tolist())) if ids is not None else []
        self.publisher.publish(String(data=json.dumps({"ids": visible})))


def main():
    rclpy.init()
    node = MarkerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
