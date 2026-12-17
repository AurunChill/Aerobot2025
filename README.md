# Аэробот 2025 · Полёт по линии

[1. Поиск QR-кодов](https://github.com/AurunChill/Aerobot2025/tree/task_1)　·　[2. Поиск объектов](https://github.com/AurunChill/Aerobot2025/tree/task_2)　·　**3. Полёт по линии**

Экспериментальная миссия для гоночной трассы. Алгоритм оценивает положение линии в кадре и корректирует направление полёта. Для прохождения кольца предусмотрена отдельная поправка по высоте.

**[Установка и настройка](docs/install.md)**　·　[Параметры дрона](info.md)　·　[Код миссии](src/aerobot_qr_search/aerobot_qr_search/missions/race_mission.py)

## Запуск в Gazebo

Для этой версии нужны **ROS 2 Kilted**, **Gazebo Ionic** и **PX4**. В инструкции проекта указана версия PX4 1.15.4.

1. В корне ветки `task_3` выполните `bash launch.sh`. Скрипт соберёт пакеты ROS 2 и покажет меню.
2. Выберите **7** — [`aerobot_third_test_mavros.launch.py`](src/aerobot_gz_sim/launch/aerobot_third_test_mavros.launch.py). Дождитесь загрузки сцены и подключения MAVROS.
3. Во втором терминале откройте тот же каталог, подключите окружение ROS 2 и выполните `bash launch_qr_search.sh`.

## Как устроена миссия

Во всех трёх ветках запускается пакет `aerobot_qr_search`. В этой ветке [точка входа](src/aerobot_qr_search/aerobot_qr_search/aerobot_qr_search.py) выбирает `RaceMission`.

В классе `RaceMission` метод `line_adjustments` вычисляет поправку по линии, а `detect_ring_height_adjustment` обрабатывает изображение с передней камеры.
