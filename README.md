# Аэробот 2025 · Поиск объектов

[1. Поиск QR-кодов](https://github.com/AurunChill/Aerobot2025/tree/task_1)　·　**2. Поиск объектов**　·　[3. Полёт по линии](https://github.com/AurunChill/Aerobot2025/tree/task_3)

Дрон сканирует комнаты и ищет объекты по изображениям с камеры. Миссия хранит комнаты и проходы между ними в графе. По нему она выбирает путь к следующей комнате и управляет переходом через проём.

**[Установка и настройка](docs/install.md)**　·　[Параметры дрона](info.md)　·　[Код миссии](src/aerobot_qr_search/aerobot_qr_search/missions/obj_miss.py)

## Запуск в Gazebo

Для этой версии нужны **ROS 2 Kilted**, **Gazebo Ionic** и **PX4**. В инструкции проекта указана версия PX4 1.15.4.

1. В корне ветки `task_2` выполните `bash launch.sh`. Скрипт соберёт пакеты ROS 2 и покажет меню.
2. Выберите **5** — [`aerobot_second_test_mavros.launch.py`](src/aerobot_gz_sim/launch/aerobot_second_test_mavros.launch.py). Дождитесь загрузки сцены и подключения MAVROS.
3. Во втором терминале откройте тот же каталог, подключите окружение ROS 2 и выполните `bash launch_qr_search.sh`.

## Как устроена миссия

Во всех трёх ветках запускается пакет `aerobot_qr_search`. В этой ветке [точка входа](src/aerobot_qr_search/aerobot_qr_search/aerobot_qr_search.py) выбирает `ObjMiss`.

За обработку изображения отвечает [детектор](src/aerobot_qr_search/aerobot_qr_search/detector.py). В классе `RoomGraph` можно проследить, как алгоритм находит общие проёмы и строит маршрут между комнатами.
