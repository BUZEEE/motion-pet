import math
import time
import random

import pygame


# ==================================================
# Configuration
# ==================================================

WIDTH = 480
HEIGHT = 320

BACKGROUND = (12, 18, 24)

COLORS = {
    "NEUTRAL": (110, 231, 183),
    "HAPPY": (250, 204, 21),
    "SURPRISED": (251, 146, 60),
    "SLEEPY": (165, 180, 252),
    "CURIOUS": (103, 232, 249),
    "LONELY": (148, 163, 184)
}


# ==================================================
# Pet Renderer
# ==================================================

class PetRenderer:

    def __init__(self):

        pygame.init()

        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption("Motion Pet")

        self.clock = pygame.time.Clock()

        now = time.perf_counter()

        self.next_blink = (
            now + random.uniform(2, 5)
        )

        self.blink_until = 0.0

        self.eye_offset = 0.0
        self.target_offset = 0.0

        self.next_look = now + 2.0

    # ==============================================
    # Eye animation
    # ==============================================

    def update_animation(self):

        now = time.perf_counter()

        # Random blinking
        if now >= self.next_blink:

            self.blink_until = now + 0.14

            self.next_blink = (
                now + random.uniform(2, 5)
            )

        # Random eye movement
        if now >= self.next_look:

            self.target_offset = random.uniform(
                -12, 12
            )

            self.next_look = (
                now + random.uniform(1, 4)
            )

        # Smooth eye movement
        self.eye_offset += (
            self.target_offset - self.eye_offset
        ) * 0.08

        return now < self.blink_until

    # ==============================================
    # Draw curve
    # ==============================================

    def draw_curve(
        self,
        x,
        y,
        width,
        height,
        color,
        reverse=False,
        thickness=6
    ):

        points = []

        for i in range(31):

            t = i / 30

            px = x - width / 2 + width * t

            curve = math.sin(t * math.pi)

            py = (
                y - curve * height
                if reverse
                else y + curve * height
            )

            points.append((
                int(px),
                int(py)
            ))

        pygame.draw.lines(
            self.screen,
            color,
            False,
            points,
            thickness
        )

    # ==============================================
    # Draw eyes
    # ==============================================

    def draw_eyes(self, expression, color, blinking):

        left_x = int(155 + self.eye_offset)
        right_x = int(325 + self.eye_offset)

        eye_y = 130

        for x in [left_x, right_x]:

            # Blinking or sleeping
            if blinking or expression == "SLEEPY":

                pygame.draw.line(
                    self.screen,
                    color,
                    (x - 32, eye_y),
                    (x + 32, eye_y),
                    8
                )

            # Happy eyes
            elif expression == "HAPPY":

                self.draw_curve(
                    x,
                    eye_y + 10,
                    65,
                    30,
                    color,
                    reverse=True,
                    thickness=9
                )

            # Surprised eyes
            elif expression == "SURPRISED":

                pygame.draw.circle(
                    self.screen,
                    color,
                    (x, eye_y),
                    38,
                    7
                )

            # Curious eyes
            elif expression == "CURIOUS":

                radius = (
                    34 if x == left_x else 24
                )

                pygame.draw.circle(
                    self.screen,
                    color,
                    (x, eye_y),
                    radius
                )

            # Lonely eyes
            elif expression == "LONELY":

                self.draw_curve(
                    x,
                    eye_y - 10,
                    65,
                    28,
                    color,
                    thickness=7
                )

            # Neutral eyes
            else:

                rect = pygame.Rect(
                    x - 26,
                    eye_y - 40,
                    52,
                    80
                )

                pygame.draw.rect(
                    self.screen,
                    color,
                    rect,
                    border_radius=24
                )

    # ==============================================
    # Draw mouth
    # ==============================================

    def draw_mouth(self, expression, color):

        center_x = WIDTH // 2
        mouth_y = 220

        if expression == "SURPRISED":

            pygame.draw.ellipse(
                self.screen,
                color,
                (
                    center_x - 15,
                    mouth_y - 15,
                    30,
                    36
                )
            )

        elif expression == "HAPPY":

            self.draw_curve(
                center_x,
                mouth_y,
                80,
                30,
                color
            )

        elif expression == "LONELY":

            self.draw_curve(
                center_x,
                mouth_y,
                50,
                15,
                color,
                reverse=True
            )

        elif expression == "SLEEPY":

            pygame.draw.ellipse(
                self.screen,
                color,
                (
                    center_x - 10,
                    mouth_y - 5,
                    20,
                    25
                ),
                4
            )

        elif expression == "CURIOUS":

            pygame.draw.line(
                self.screen,
                color,
                (center_x - 15, mouth_y),
                (center_x + 15, mouth_y + 4),
                5
            )

        else:

            self.draw_curve(
                center_x,
                mouth_y,
                45,
                13,
                color
            )

    # ==============================================
    # Main rendering
    # ==============================================

    def draw(self, expression):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:

                if event.key in (
                    pygame.K_ESCAPE,
                    pygame.K_q
                ):
                    return False

        self.screen.fill(BACKGROUND)

        color = COLORS.get(
            expression,
            COLORS["NEUTRAL"]
        )

        blinking = self.update_animation()

        self.draw_eyes(
            expression,
            color,
            blinking
        )

        self.draw_mouth(
            expression,
            color
        )

        pygame.display.flip()

        return True

    # ==============================================
    # Cleanup
    # ==============================================

    def close(self):

        pygame.quit()


# ==================================================
# Standalone animation test
# ==================================================

def main():

    renderer = PetRenderer()

    expressions = [
        "NEUTRAL",
        "HAPPY",
        "SURPRISED",
        "CURIOUS",
        "SLEEPY",
        "LONELY"
    ]

    index = 0

    last_change = time.perf_counter()

    running = True

    try:

        while running:

            now = time.perf_counter()

            if now - last_change >= 3.0:

                index = (
                    index + 1
                ) % len(expressions)

                last_change = now

            expression = expressions[index]

            running = renderer.draw(
                expression
            )

            renderer.clock.tick(60)

    finally:

        renderer.close()


if __name__ == "__main__":
    main()