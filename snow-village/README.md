# 해 질 무렵 눈 덮인 산속 마을

`snow-village-dusk.png` (2560x1440), Blender 5.3.1 Cycles.

[cinematic-city-blender](https://github.com/Prithvi-Web/cinematic-city-blender) (MIT) 의 `examples/village` 를 바탕으로
카메라, 해의 방향, 구름, 연기, 색 보정을 바꾼 장면입니다. 이 폴더에는 바뀐 파일만 있습니다.
다시 만들려면 원본 예제의 README 1~3단계 뒤에 이 폴더의 파일을 프로젝트에 덮어쓰고 `./still.sh out 2560 64 10` 을 실행합니다.

## 영상 (`snow-village-dusk.mp4`)

1280×720, 24fps, 120프레임(5초). `film/`에는 사진용 프로젝트에서 바뀐 파일만 있습니다.

- `film/shot.json`: 카메라 이동
- `film/assets/dressing.py`: 길 위 사람들의 걷기
- `film/pipeline/plume.py`: 움직이는 굴뚝 연기 (`comp.py --plume`으로 사용)

## 눈 내리는 영상 (`snow-village-snowfall.mp4`)

위 영상의 완성 프레임에 `film/pipeline/snowfall.py`로 눈을 입혔습니다. 다시 렌더하지 않으며, `--amount`로 눈의 양을 조절합니다(이 영상은 1.5).
