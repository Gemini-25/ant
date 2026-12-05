"""Dear PyGui 화면 (명세 9장).

``from ant_kingdom.ui.app import App`` 로 쓴다. 이 패키지를 import 하는 것만으로는
Dear PyGui 를 불러오지 않는다(헤드리스 실행·테스트용).
"""


def run_app(**kwargs) -> int:
    """앱을 만들고 실행한다. 인자는 ``App`` 과 같다."""
    from .app import App

    app = App(**kwargs)
    try:
        return app.run()
    finally:
        app.close()
