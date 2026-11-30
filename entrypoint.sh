#!/bin/sh
# скрипт при старте контейнера

set -eu # завершать скрипт при ошибке вып. команды; считать обращение к неопр. переменной ошибкой


if [ "$#" -ne 1 ]; then # если кол-во аргументов != 1, вывести сообщение о том, как пользоваться
    printf '%s\n' 'Usage: /entrypoint.sh ping|T2|T3|T4|T5' >&2
    exit 64
fi

case "$1" in # выбираем модели
    ping)
        # Не использовать здесь ROS: stdout belongs to the JSON protocol.
        cd /opt/participant
        exec python3 -m participant.ping
        ;;
    T2)
        # Подключаем ROS и типы Unitree только для запуска блока безопасности.
        cd /opt/participant
        exec /bin/bash -ec 'source /opt/ros/humble/setup.bash; source /opt/go1_interfaces/local_setup.bash; exec python3 -m participant.t2_node'
        ;;
    T4)
        # Одометрия получает датчики Gazebo и публикует позу в ROS.
        cd /opt/participant
        exec /bin/bash -ec 'source /opt/ros/humble/setup.bash; exec python3 -m participant.t4_node'
        ;;
    T3)
        cd /opt/participant
        exec /bin/bash -ec 'source /opt/ros/humble/setup.bash; source /opt/go1_interfaces/local_setup.bash; exec python3 -m participant.t3_node'
        ;;
    T5)
        cd /opt/participant
        exec /bin/bash -ec 'source /opt/ros/humble/setup.bash; exec ros2 launch /opt/participant/participant/t5.launch.py'
        ;;
    *) # чет не то
        printf 'Unknown mode: %s\n' "$1" >&2
        exit 64
        ;;
esac
