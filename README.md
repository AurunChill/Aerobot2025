# Аэробот 2025 · Поиск QR-кодов

**1. Поиск QR-кодов**　·　[2. Поиск объектов](https://github.com/AurunChill/Aerobot2025/tree/task_2)　·　[3. Полёт по линии](https://github.com/AurunChill/Aerobot2025/tree/task_3)

Дрон обследует комнату и ищет QR-коды. Чтобы попасть в соседнюю комнату, он находит проём по сканам лидара, выравнивается перед ним и проходит через центр. В конце миссии дрон ищет площадку для посадки.

**[Установка и настройка](docs/install.md)**　·　[Параметры дрона](info.md)　·　[Код миссии](src/aerobot_qr_search/aerobot_qr_search/missions/qr_miss.py)

## Запуск в Gazebo

Для этой версии нужны **ROS 2 Kilted**, **Gazebo Ionic** и **PX4**. В инструкции проекта указана версия PX4 1.15.4.

1. В корне ветки `task_1` выполните `bash launch.sh`. Скрипт соберёт пакеты ROS 2 и покажет меню.
2. Выберите **2** — [`aerobot_first_test_mavros.launch.py`](src/aerobot_gz_sim/launch/aerobot_first_test_mavros.launch.py). Дождитесь загрузки сцены и подключения MAVROS.
3. Во втором терминале откройте тот же каталог, подключите окружение ROS 2 и выполните `bash launch_qr_search.sh`.

## Как устроена миссия

Во всех трёх ветках запускается пакет `aerobot_qr_search`. В этой ветке [точка входа](src/aerobot_qr_search/aerobot_qr_search/aerobot_qr_search.py) выбирает `QrMiss`.

[Планировщик маршрута](src/aerobot_qr_search/aerobot_qr_search/pathfinder.py) строит путь внутри комнаты. [Обработка лидара](src/aerobot_qr_search/aerobot_qr_search/mavros_lidar.py) выделяет проёмы.
