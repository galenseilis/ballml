import unittest

from models import Ball

class Test1DBall(unittest.TestCase):
    def setUp(self):
        self.metric = lambda x, y: abs(x - y)  # metric for 1D space
        self.ball1 = Ball(0, 5, self.metric)  # ball centered at 0 with radius 5
        self.ball2 = Ball(10, 3, self.metric)  # ball centered at 10 with radius 3
        self.ball3 = Ball(7, 4, self.metric)  # ball centered at 7 with radius 4

    def test_distance_to_point(self):
        self.assertEqual(self.ball1.distance_to_point(2), 3)
        self.assertEqual(self.ball1.distance_to_point(5), 0)
        self.assertEqual(self.ball1.distance_to_point(7), 2)
        self.assertEqual(self.ball2.distance_to_point(10), 0)
        self.assertEqual(self.ball2.distance_to_point(13), 3)
        self.assertEqual(self.ball3.distance_to_point(11), 4)

    def test_point_in_ball(self):
        self.assertTrue(self.ball1.point_in_ball(2))
        self.assertTrue(self.ball1.point_in_ball(-3))
        self.assertFalse(self.ball1.point_in_ball(7))
        self.assertTrue(self.ball2.point_in_ball(9))
        self.assertTrue(self.ball2.point_in_ball(10))
        self.assertFalse(self.ball2.point_in_ball(13))
        self.assertTrue(self.ball3.point_in_ball(7))
        self.assertTrue(self.ball3.point_in_ball(10))
        self.assertFalse(self.ball3.point_in_ball(1))

    def test_balls_intersect(self):
        self.assertTrue(self.ball1.balls_intersect(self.ball2))
        self.assertTrue(self.ball2.balls_intersect(self.ball3))
        self.assertFalse(self.ball1.balls_intersect(self.ball3))
        self.assertFalse(self.ball2.balls_intersect(self.ball1))
        self.assertFalse(self.ball3.balls_intersect(self.ball1))
        self.assertTrue(self.ball3.balls_intersect(Ball(0, 8, self.metric)))

