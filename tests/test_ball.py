import unittest

from ballml.models import Ball


class Test1DBall(unittest.TestCase):
    def setUp(self):
        self.metric = lambda x, y: abs(x - y)  # metric for 1D space
        self.ball1 = Ball(0, 5, self.metric)  # ball centered at 0 with radius 5
        self.ball2 = Ball(10, 3, self.metric)  # ball centered at 10 with radius 3
        self.ball3 = Ball(7, 4, self.metric)  # ball centered at 7 with radius 4

    def test_distance_to_point(self):
        # point inside the ball -> distance to the ball is 0
        self.assertEqual(self.ball1.distance_to_point(2), 0)
        self.assertEqual(self.ball1.distance_to_point(5), 0)
        # point outside -> distance from boundary
        self.assertEqual(self.ball1.distance_to_point(7), 2)
        self.assertEqual(self.ball2.distance_to_point(10), 0)
        self.assertEqual(self.ball2.distance_to_point(14), 1)
        self.assertEqual(self.ball3.distance_to_point(12), 1)

    def test_point_in_ball(self):
        self.assertTrue(self.ball1.point_in_ball(2))
        self.assertTrue(self.ball1.point_in_ball(-5))
        self.assertFalse(self.ball1.point_in_ball(7))
        self.assertTrue(self.ball2.point_in_ball(9))
        self.assertTrue(self.ball2.point_in_ball(13))  # on boundary
        self.assertFalse(self.ball2.point_in_ball(14))
        self.assertTrue(self.ball3.point_in_ball(7))
        self.assertTrue(self.ball3.point_in_ball(11))
        self.assertFalse(self.ball3.point_in_ball(2))

    def test_balls_intersect(self):
        # [ -5,5] and [7,13] are disjoint (gap of 2)
        self.assertFalse(self.ball1.balls_intersect(self.ball2))
        # [7,13] and [3,11] overlap
        self.assertTrue(self.ball2.balls_intersect(self.ball3))
        # [-5,5] and [3,11] overlap
        self.assertTrue(self.ball1.balls_intersect(self.ball3))
        self.assertTrue(self.ball3.balls_intersect(self.ball1))
        self.assertTrue(self.ball3.balls_intersect(Ball(0, 8, self.metric)))
