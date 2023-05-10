'''Module with models and associated objects.'''


class Ball:
    '''A metric-induced ball'''
    def __init__(self, center, radius, metric):
        '''Fun fact, "metric" doesn't have to be a formal metric!.'''
        self.center = center
        self.radius = radius
        self.metric = metric

    def distance_to_point(self, point):
        '''Distance between ball and a point.'''
        return  max(self.metric(self.center, point) - self.radius, 0)

    def point_in_ball(self, point):
        '''Indicates whether a point is within this ball.'''
        if self.metric(self.center, point) - self.radius <= 0:
            return True
        return False

    def balls_intersect(self, other_ball):
        '''Indicates whether this ball intersects with another ball.'''
        distance_between_centers = self.metric(self.center, other_ball.center)
        sum_of_radii = self.radius + other_ball.radius
        return distance_between_centers < sum_of_radii
        
    def balls_touch(self, other_ball):
        '''Indicates whether this ball just touches another ball.'''
        distance_between_centers = self.metric(self.center, other_ball.center)
        sum_of_radii = self.radius + other_ball.radius
        return distance_between_centers == sum_of_radii

class BallCoverClassifier:
    ...

class BallCoverRegressor:
    ...

class RandomArrangementClassifier:
    '''Ensemble of BallCoverClassifier.'''
    ...

class RandomArrangementRegressor:
    '''Ensemble of BallCoverRegressor.'''
    ...
