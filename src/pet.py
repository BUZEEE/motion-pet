import time
import random


class Pet:

    def __init__(self):

        self.expression = "NEUTRAL"

        self.happiness = 50.0
        self.energy = 100.0
        self.curiosity = 50.0

        now = time.perf_counter()

        self.last_update = now
        self.state_start = now

        self.last_activity = "WAITING"

        self.expression_until = now

        self.next_random_event = (
            now + random.uniform(8, 16)
        )

    # ==============================================
    # Expression control
    # ==============================================

    def react(self, expression, duration=2.0):

        self.expression = expression

        self.expression_until = (
            time.perf_counter() + duration
        )

    # ==============================================
    # Update
    # ==============================================

    def update(self, activity):

        now = time.perf_counter()

        dt = now - self.last_update
        self.last_update = now

        # ------------------------------------------
        # Ignore incomplete predictions
        # ------------------------------------------

        if activity == "WAITING":
            return self.expression

        # ------------------------------------------
        # Activity change
        # ------------------------------------------

        if activity != self.last_activity:

            previous_activity = self.last_activity

            self.state_start = now
            self.last_activity = activity

            if activity == "HIGH":

                self.react(
                    random.choice([
                        "SURPRISED",
                        "HAPPY",
                        "CURIOUS"
                    ]),
                    duration=2.0
                )

            elif activity == "NORMAL":

                self.react(
                    random.choice([
                        "HAPPY",
                        "CURIOUS"
                    ]),
                    duration=2.0
                )

            elif (
                previous_activity == "ABSENT"
                and activity == "LOW"
            ):

                self.react("HAPPY", duration=3.0)

        state_duration = now - self.state_start

        # ------------------------------------------
        # Internal state
        # ------------------------------------------

        if activity == "LOW":

            self.energy -= dt * 0.3

        elif activity == "NORMAL":

            self.happiness += dt * 0.8
            self.curiosity += dt * 0.4

        elif activity == "HIGH":

            self.happiness += dt * 1.2
            self.energy -= dt * 0.6

        elif activity == "ABSENT":

            self.happiness -= dt * 0.8

        # Limit state variables
        self.happiness = max(
            0, min(100, self.happiness)
        )

        self.energy = max(
            0, min(100, self.energy)
        )

        self.curiosity = max(
            0, min(100, self.curiosity)
        )

        # ------------------------------------------
        # Long-term activity
        # ------------------------------------------

        if now >= self.expression_until:

            if (
                activity == "ABSENT"
                and state_duration >= 2
            ):

                self.expression = "LONELY"

            elif (
                activity == "LOW"
                and state_duration >= 15
            ):

                self.expression = "SLEEPY"

            else:

                self.expression = "NEUTRAL"

            # --------------------------------------
            # Random autonomous behavior
            # --------------------------------------

            if (
                now >= self.next_random_event
                and activity != "ABSENT"
            ):

                self.react(
                    random.choice([
                        "HAPPY",
                        "CURIOUS",
                        "NEUTRAL"
                    ]),
                    duration=random.uniform(1.0, 3.0)
                )

                self.next_random_event = (
                    now + random.uniform(8, 16)
                )

        return self.expression