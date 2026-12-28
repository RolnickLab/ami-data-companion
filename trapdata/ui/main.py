# import newrelic.agent
# newrelic.agent.initialize(environment="staging")

import json
import pathlib

# import multiprocessing
import threading
import time

import kivy
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.properties import (
    BooleanProperty,
    ObjectProperty,
    StringProperty,
)
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.screenmanager import NoTransition, ScreenManager
from kivy.uix.settings import SettingsWithSidebar
from rich import print
from sqlalchemy import orm

from trapdata import logger, ml
from trapdata.db.models.detections import export_detected_objects, get_detected_objects
from trapdata.db.models.events import (
    export_monitoring_sessions,
    get_monitoring_sessions_from_db,
)
from trapdata.db.models.queue import clear_all_queues
from trapdata.settings import Settings
from trapdata.ui.pipeline import PipelineProgress, start_pipeline

from .menu import DataMenuScreen
from .playback import ImagePlaybackScreen
from .queue import QueueScreen
from .species_summary import SpeciesSummaryGridScreen
from .summary import SpeciesSummaryScreen

kivy.require("2.1.0")


# @TODO move this class to the db.models.queue module, it shouldn't be a Kivy object
class Queue(Label):
    app = ObjectProperty()
    status_str = StringProperty("Ready")
    running = BooleanProperty(False)
    paused = BooleanProperty(False)
    pausing = BooleanProperty(False)
    clock = ObjectProperty(allownone=True)
    bgtask = ObjectProperty(allownone=True)

    def start(self, *args, single: bool = False):
        if self.running:
            if self.paused:
                self.progress.resume.set()
                self.paused = False
                self.status_str = self.progress.stage
            return
        self.progress = PipelineProgress()
        self.status_str = self.progress.stage
        self.paused = self.pausing = False
        self.running = True
        self.bgtask = threading.Thread(
            target=self._process,
            args=(self.app.db_path, self.app.image_base_path, self.app.config, single),
            daemon=True,
            name="Trapdata Queue Processor",
        )
        self.bgtask.start()
        self.clock = Clock.schedule_interval(self.check_queue, 0.25)

    def _process(self, db_path, image_base_path, config, single):
        try:
            start_pipeline(db_path, image_base_path, config, single, self.progress)
        except Exception as error:
            logger.exception("Queue processing failed")
            self.progress.stage = f"{self.progress.stage} failed: {error}"
        else:
            self.progress.stage = "Processing complete"

    def check_queue(self, *args):
        if self.bgtask.is_alive():
            if self.progress.paused.is_set() and not self.progress.resume.is_set():
                self.pausing = False
                self.paused = True
                self.status_str = (
                    f"Paused - {self.progress.stage}. Keep the app open to resume."
                )
            elif not self.pausing:
                self.status_str = self.progress.stage
            return
        self.status_str = self.progress.stage
        self.paused = False
        self.pausing = self.running = False
        self.clock = self.bgtask = None
        menu = self.app.screen_manager.get_screen("menu")
        menu.reload()
        return False

    def stop(self, *args):
        if self.running and not self.paused:
            self.pausing = True
            self.status_str = "Pausing after the current step..."
            self.progress.resume.clear()

    def clear(self):
        if not self.running:
            clear_all_queues(self.app.db_path, self.app.image_base_path)


class TrapDataApp(App):
    # @TODO this db_session is not currently used, but may be more
    # convenient that the current usage of DB sessions.
    queue = ObjectProperty(rebind=True)
    image_base_path = StringProperty(allownone=True)
    screen_manager = ObjectProperty()
    use_kivy_settings = False
    app_settings = ObjectProperty()

    def on_stop(self):
        # The Kivy event loop is about to stop, set a stop signal;
        # otherwise the app window will close, but the Python process will
        # keep running until all secondary threads exit.
        # @TODO Set stop byte in the database
        # @TODO stop background threads
        # Disabling multiprocessing now, due to cross-platform issues
        # for child in multiprocessing.active_children():
        #     try:
        #         logger.info(f"Killing child process {child}")
        #         child.kill()
        #         logger.info(f"Waiting for child process {child}")
        #         child.join()
        #         logger.info(f"Clean up child process {child}")
        #         child.close()
        #     except ValueError:
        #         pass
        orm.close_all_sessions()

    @property
    def db_path(self) -> str:
        return self.config.get("paths", "database_url")

    def build(self):
        self.title = "AMI Trap Data Companion"
        self.settings_cls = SettingsWithSidebar

        # Just in case we are in a bind:
        Window.fullscreen = 0
        Window.show_cursor = True
        # Window.clearcolor = (1, 1, 1, 1.0)
        # Window.size = (600, 400)

        sm = ScreenManager(transition=NoTransition())
        sm.add_widget(DataMenuScreen(name="menu"))
        sm.add_widget(ImagePlaybackScreen(name="playback"))
        sm.add_widget(SpeciesSummaryScreen(name="summary"))
        sm.add_widget(SpeciesSummaryGridScreen(name="species_grid"))
        sm.add_widget(QueueScreen(name="queue"))
        self.screen_manager = sm

        self.refresh_app_settings()

        return sm

    def refresh_app_settings(self):
        """
        Create a Pydantic BaseSettings instance for accessing
        the app settings in a standardized way whether functions are called
        from the GUI, from the CLI or another API.

        The Settings class reads the Kivy settings file.
        """
        self.app_settings = Settings(_env_file=None)  # noqa
        print(self.app_settings)

    def on_config_change(self, config, section, key, value):
        if key == "image_base_path":
            self.image_base_path = value
        self.refresh_app_settings()
        return super().on_config_change(config, section, key, value)

    def on_image_base_path(self, *args):
        """
        When a base path is set, create a queue status
        """
        if self.screen_manager.current == "menu":
            self.screen_manager.current_screen.image_base_path = self.image_base_path

        if self.queue and self.queue.running:
            return
        if self.queue and self.queue.clock:
            Clock.unschedule(self.queue.clock)
        self.queue = Queue(app=self)

    def start_queue(self, single=False):
        if self.queue:
            self.queue.start(single=single)
        else:
            logger.warn("No queue found!")

    def stop_queue(self):
        if self.queue:
            self.queue.stop()
        else:
            logger.warn("No queue found!")

    def clear_queue(self):
        if self.queue:
            self.queue.clear()
        else:
            logger.warn("No queue found!")

    def build_config(self, config):
        # @TODO get these defaults from settings.py
        default_db_connection_string = (
            f"sqlite+pysqlite:///{pathlib.Path(self.user_data_dir) / 'trapdata.db'}"
        )
        config.setdefaults(
            "paths",
            {
                "image_base_path": "",  # Using None here gets converted into a string
                "user_data_path": self.user_data_dir,
                "database_url": default_db_connection_string,
            },
        )
        config.setdefaults(
            "models",
            {
                "localization_model": ml.models.DEFAULT_OBJECT_DETECTOR,
                "binary_classification_model": ml.models.DEFAULT_BINARY_CLASSIFIER,
                "species_classification_model": ml.models.DEFAULT_SPECIES_CLASSIFIER,
                "feature_extractor": ml.models.DEFAULT_FEATURE_EXTRACTOR,
                "classification_threshold": 0.6,
            },
        )
        config.setdefaults(
            "performance",
            {
                "use_gpu": 1,
                "localization_batch_size": 2,
                "classification_batch_size": 20,
                "num_workers": 1,
            },
        )
        # config.write()

    def open_settings(self, *args):
        # F1 also opens the settings, even when the buttons are disabled.
        if self.queue and self.queue.running:
            return False
        return super().open_settings(*args)

    def build_settings(self, settings):
        kivy_settings = {}
        properties = Settings.schema()["properties"]  # Main list of settings
        definitions = Settings.schema()["definitions"]  # Enum choices for drop-downs
        for key, options in properties.items():
            section = options.get("kivy_section", "Other")
            type_ = options.get("kivy_type", "string")
            kivy_settings.setdefault(section, [])
            setting = {
                "key": key,
                "type": type_,
                "title": options["title"],
                "desc": options["description"],
                "section": section,
            }
            # @TODO the following seems sketchy, is there a parser for this format? (OpenAPI?)
            if type_ == "options" and "allOf" in options:
                choice_type = options["allOf"][0]["$ref"].split("/")[-1]
                choices = definitions[choice_type]["enum"]
                setting["options"] = choices
            kivy_settings[section].append(setting)

        for section, items in kivy_settings.items():
            settings.add_json_panel(
                section.title(),
                self.config,
                data=json.dumps(items, default=str),
            )
        logger.info(f"Kivy settings file: {self.config.filename}")

    def export_events(self):
        """
        User initiated export of Monitoring Sessions / Survey Events
        with a pop-up.
        """
        app = self
        user_data_path = app.config.get("paths", "user_data_path")
        items = list(
            get_monitoring_sessions_from_db(
                db_path=app.db_path, base_directory=app.image_base_path
            )
        )
        timestamp = int(time.time())
        trap = pathlib.Path(app.image_base_path).name
        report_name = f"{trap}-monitoring_events-{timestamp}"
        filepath = export_monitoring_sessions(
            items=items,
            directory=user_data_path,
            report_name=report_name,
        )
        if filepath:
            logger.info(f"Exported monitoring events to {filepath}")
            msg = (
                f"{len(items)} events have been exported to: \n\n"
                f'"{filepath.name}" \n\n'
                f"In the directory: \n{filepath.parent} \n"
            )
        else:
            msg = "Nothing exported, no report created"
            logger.warn(msg)
        Popup(
            title="Report exported",
            content=Label(text=msg),
            size_hint=(None, None),
            size=("550dp", "220dp"),
        ).open()

    def export_detections(self, detected_objects=None, report_name=None):
        """
        User initiated export of Detected Objects with a pop-up.
        """
        app = self
        user_data_path = app.config.get("paths", "user_data_path")
        objects = list(
            detected_objects
            or get_detected_objects(
                db_path=app.db_path,
                image_base_path=app.config.get("paths", "image_base_path"),
                classification_threshold=app.config.get(
                    "models", "classification_threshold"
                ),
            )
        )
        timestamp = int(time.time())
        trap = pathlib.Path(app.image_base_path).name
        report_name = report_name or f"{trap}-all-detections-{timestamp}"
        filepath = export_detected_objects(
            items=objects,
            directory=user_data_path,
            report_name=report_name,
        )
        if filepath:
            logger.info(f"Exported detections to {filepath}")
            msg = (
                f"{len(objects)} detected objects have been exported to: \n\n"
                f'"{filepath.name}" \n\n'
                f"In the directory: \n{filepath.parent} \n"
            )
        else:
            msg = "Nothing exported, no report created"
            logger.warn(msg)
        Popup(
            title="Report exported",
            content=Label(text=msg),
            size_hint=(None, None),
            size=("550dp", "220dp"),
        ).open()


# @newrelic.agent.background_task()
def run():
    TrapDataApp().run()
    # loop = asyncio.get_event_loop()
    # loop.run_until_complete(TrapDataAnalyzer().async_run())
    # loop.close()
