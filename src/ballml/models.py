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

    def balls_intersect(self, ball):
        '''Indicates whether this ball intersects with another ball.'''
        ...
